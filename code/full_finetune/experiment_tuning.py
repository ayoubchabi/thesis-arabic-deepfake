"""
Hyperparameter tuning: AraBERT + CamelBERT × 3 temperature datasets × 4 configs.

Saves per-epoch train/val loss + metrics to results/tuning_results.csv.
Crash-safe: skips completed runs on re-run.

Usage:
    python experiment_tuning.py
    python experiment_tuning.py --models arabert,camelbert-msa
    python experiment_tuning.py --temps low,medium,high
"""
import sys, os, json, argparse, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback, set_seed
)
from datasets import Dataset

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, PRIMARY_MODELS, TEMP_KEYS, DATASET_TEMPS, TUNING_GRID,
    DATA_DIR, RESULTS_DIR,
    SEED, MAX_LEN, NUM_LABELS, BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL,
    NUM_EPOCHS, WARMUP_RATIO, EARLY_STOP_PATIENCE, LOGGING_STEPS,
    TRAIN_RATIO, VAL_RATIO,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run


def run_single_experiment(model_key, dataset_key, config, device):
    """Run one training + evaluation. Returns dict with metrics and per-epoch losses."""
    hf_name = MODEL_CHOICES[model_key]
    dataset_path = DATA_DIR / DATASET_TEMPS[dataset_key]["file"]
    suffix = f"{model_key}_{dataset_key}_{config['name']}"
    print(f"\n{'='*70}")
    print(f"  {suffix}")
    print(f"  Model: {hf_name} | LR={config['lr']} | WD={config['wd']} | "
          f"Dropout={config['dropout']} | Freeze={config['freeze']}")
    print(f"{'='*70}")

    set_seed(SEED)

    # ── Load data ──
    _, df = load_dataset(dataset_path)
    train_df, val_df, test_df = document_level_split(df)

    # ── Tokenize ──
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    datasets = {}
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        ds = Dataset.from_pandas(
            split_df[["text", "label_int"]].rename(columns={"label_int": "labels"})
        )
        ds = ds.map(tokenize_fn, batched=True, batch_size=64)
        ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        datasets[name] = ds

    # ── Model ──
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=NUM_LABELS,
        id2label={0: "Human", 1: "AI"},
        label2id={"Human": 0, "AI": 1},
    )

    # Apply dropout override
    if config["dropout"] != model.config.hidden_dropout_prob:
        model.config.hidden_dropout_prob = config["dropout"]
        if hasattr(model, "dropout"):
            model.dropout = nn.Dropout(config["dropout"])

    # Freeze layers
    if config["freeze"] > 0:
        if config["freeze"] >= 1:
            for p in model.bert.embeddings.parameters():
                p.requires_grad = False
            n_transformer = min(config["freeze"] - 1, len(model.bert.encoder.layer))
            for i in range(n_transformer):
                for p in model.bert.encoder.layer[i].parameters():
                    p.requires_grad = False

    model.to(device)

    # ── Trainer ──
    train_labels = train_df["label_int"].values
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_labels)
    cw = torch.tensor(weights, dtype=torch.float).to(device)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = nn.CrossEntropyLoss(weight=cw)(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_ai": f1_score(labels, preds, pos_label=1, zero_division=0),
            "f1_human": f1_score(labels, preds, pos_label=0, zero_division=0),
        }

    n_steps = (len(datasets["train"]) // BATCH_SIZE_TRAIN) * NUM_EPOCHS
    warmup = int(WARMUP_RATIO * n_steps)
    use_fp16 = torch.cuda.is_available()

    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / f"ckpt_{suffix}"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config["lr"],
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=config["wd"],
        warmup_steps=warmup,
        load_best_model_at_end=True,
        metric_for_best_model="f1_ai",
        greater_is_better=True,
        logging_steps=LOGGING_STEPS,
        seed=SEED,
        fp16=use_fp16,
        report_to="none",
        save_total_limit=1,
    )

    trainer = WeightedTrainer(
        model=model, args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    # ── Train ──
    trainer.train()

    # Extract per-epoch losses from trainer log_history
    epoch_data = []
    for entry in trainer.state.log_history:
        if "eval_loss" in entry:
            epoch_data.append({
                "epoch": entry.get("epoch", 0),
                "train_loss": entry.get("loss", None) or _find_train_loss(trainer.state.log_history, entry.get("epoch", 0)),
                "val_loss": entry["eval_loss"],
                "val_accuracy": entry.get("eval_accuracy", 0),
                "val_f1_ai": entry.get("eval_f1_ai", 0),
            })

    # ── Test ──
    preds = trainer.predict(datasets["test"])
    logits_test = preds.predictions
    y_proba = torch.softmax(torch.tensor(logits_test), dim=-1).numpy()
    y_pred = np.argmax(logits_test, axis=-1)
    y_true = test_df["label_int"].values
    test_acc = accuracy_score(y_true, y_pred)
    test_f1_ai = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    test_f1_human = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    # Cleanup
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_key,
        "dataset": dataset_key,
        "config": config["name"],
        "lr": config["lr"],
        "wd": config["wd"],
        "dropout": config["dropout"],
        "freeze": config["freeze"],
        "test_accuracy": round(test_acc, 4),
        "test_f1_ai": round(test_f1_ai, 4),
        "test_f1_human": round(test_f1_human, 4),
        "n_epochs": len(epoch_data),
        "best_val_f1": max(e["val_f1_ai"] for e in epoch_data) if epoch_data else 0,
        "final_train_loss": epoch_data[-1]["train_loss"] if epoch_data else 0,
        "final_val_loss": epoch_data[-1]["val_loss"] if epoch_data else 0,
        "loss_gap": round(epoch_data[-1]["train_loss"] - epoch_data[-1]["val_loss"], 4) if epoch_data else 0,
        "epochs_detail": json.dumps(epoch_data),
    }


def _find_train_loss(log_history, target_epoch):
    """Extract training loss for a given epoch from log_history."""
    losses = [e.get("loss") for e in log_history
              if "loss" in e and "eval_loss" not in e
              and e.get("epoch", 0) == target_epoch]
    if losses:
        return losses[-1]  # Last logged step in that epoch
    losses_all = [e.get("loss") for e in log_history
                  if "loss" in e and "eval_loss" not in e]
    return losses_all[-1] if losses_all else None


def main():
    parser = argparse.ArgumentParser(description="Run tuning experiments")
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated model keys")
    parser.add_argument("--temps", type=str, default=None,
                        help="Comma-separated dataset temp keys")
    args = parser.parse_args()

    models = args.models.split(",") if args.models else PRIMARY_MODELS
    temps = args.temps.split(",") if args.temps else TEMP_KEYS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    name_short = f"tuning_{'_'.join(models)}_{'_'.join(temps)}"
    state = SafeState(name_short)
    state.load()
    results = ExperimentResult(RESULTS_DIR / "tuning_results.csv")

    for model_key in models:
        for dataset_key in temps:
            for config in TUNING_GRID:
                item_id = f"{model_key}_{dataset_key}_{config['name']}"
                if state.is_done(item_id):
                    print(f"[SKIP] {item_id} already completed")
                    continue

                try:
                    result = run_single_experiment(model_key, dataset_key, config, device)
                    results.append(**result)
                    results.save()
                    state.mark_completed(item_id)
                    state.save()
                except Exception as e:
                    import traceback
                    print(f"[ERROR] {item_id}: {e}")
                    print(traceback.format_exc()[-1500:])
                    log_experiment(name_short, "run_failed", f"{item_id}: {e}")
                    # Continue to next run — don't block the batch
                    continue

    results.save()
    print(f"\nDone! Results: {RESULTS_DIR / 'tuning_results.csv'}")


if __name__ == "__main__":
    atomic_run(main, "experiment_tuning")
