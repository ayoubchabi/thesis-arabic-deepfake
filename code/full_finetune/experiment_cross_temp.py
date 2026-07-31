"""
Cross-temperature generalization experiment.

Tests whether the model detects "AI-ness" or just a specific generation style.
- Train on temp_low (T=0.1, deterministic), test on temp_high (T=1.5, random)
- Train on temp_high, test on temp_low
- Train on medium, test on low and high

If F1 stays high → model detects AI generation, not just a temperature style.

Usage:
    python experiment_cross_temp.py
"""
import sys, os, warnings, argparse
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
    MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS, TUNING_GRID,
    DATA_DIR, RESULTS_DIR,
    SEED, MAX_LEN, NUM_LABELS, BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL,
    NUM_EPOCHS, WARMUP_RATIO, EARLY_STOP_PATIENCE, LOGGING_STEPS,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run


def train_on_one_test_on_other(train_temp, test_temp, model_key, config, device):
    hf_name = MODEL_CHOICES[model_key]
    config_name = config["name"]
    suffix = f"{model_key}_train{train_temp}_test{test_temp}_{config_name}"
    print(f"\n{'='*60}")
    print(f"  Train: {train_temp} | Test: {test_temp}")
    print(f"  Model: {hf_name} | Config: {config_name}")
    print(f"{'='*60}")

    set_seed(SEED)

    # All 3 temperature datasets share the same doc_ids, so we split
    # doc_ids FIRST using one dataset, then load segments from each temp.
    _, ref_df = load_dataset(DATA_DIR / DATASET_TEMPS[train_temp]["file"])
    tr_df, va_df, test_df_ref = document_level_split(ref_df)

    # Get the test doc_ids to filter the OTHER temperature dataset
    test_doc_ids = set(test_df_ref["doc_id"].unique())

    # Load test segments from the OTHER temperature dataset
    _, test_all_df = load_dataset(DATA_DIR / DATASET_TEMPS[test_temp]["file"])
    test_df = test_all_df[test_all_df["doc_id"].isin(test_doc_ids)].reset_index(drop=True)
    print(f"  Train segs: {len(tr_df)} | Val segs: {len(va_df)} | Test segs: {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    datasets = {}
    for name, split_df in [("train", tr_df), ("val", va_df), ("test", test_df)]:
        if split_df.empty:
            continue
        ds = Dataset.from_pandas(
            split_df[["text", "label_int"]].rename(columns={"label_int": "labels"})
        )
        ds = ds.map(tokenize_fn, batched=True, batch_size=64)
        ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        datasets[name] = ds

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=NUM_LABELS,
        id2label={0: "Human", 1: "AI"},
        label2id={"Human": 0, "AI": 1},
    )

    if config["dropout"] != model.config.hidden_dropout_prob:
        model.config.hidden_dropout_prob = config["dropout"]
        if hasattr(model, "dropout"):
            model.dropout = nn.Dropout(config["dropout"])

    if config["freeze"] > 0:
        if config["freeze"] >= 1:
            for p in model.bert.embeddings.parameters():
                p.requires_grad = False
            n_transformer = min(config["freeze"] - 1, len(model.bert.encoder.layer))
            for i in range(n_transformer):
                for p in model.bert.encoder.layer[i].parameters():
                    p.requires_grad = False
    model.to(device)

    train_labels = tr_df["label_int"].values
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
        }

    n_steps = (len(datasets["train"]) // BATCH_SIZE_TRAIN) * NUM_EPOCHS
    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / f"ckpt_{suffix}"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config["lr"],
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=config["wd"],
        warmup_steps=int(WARMUP_RATIO * n_steps),
        load_best_model_at_end=True,
        metric_for_best_model="f1_ai",
        greater_is_better=True,
        logging_steps=LOGGING_STEPS,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        save_total_limit=1,
    )

    trainer = WeightedTrainer(
        model=model, args=args,
        train_dataset=datasets["train"], eval_dataset=datasets["val"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    trainer.train()
    preds = trainer.predict(datasets["test"])
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = test_df["label_int"].values

    return {
        "model": model_key,
        "train_temp": train_temp,
        "test_temp": test_temp,
        "config": config_name,
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "test_f1_ai": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "test_f1_human": round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "test_size": len(test_df),
        "test_ai_count": int((test_df["label_int"] == 1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Cross-temperature generalization")
    parser.add_argument("--model", type=str, default="arabert")
    parser.add_argument("--config", type=str, default="default")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = next(c for c in TUNING_GRID if c["name"] == args.config)
    name_short = f"cross_temp_{args.model}_{args.config}"
    state = SafeState(name_short)
    state.load()
    results = ExperimentResult(RESULTS_DIR / f"cross_temp_results_{args.model}.csv")

    # Cross pairs: train → test
    pairs = [("low", "high"), ("high", "low"),
             ("medium", "low"), ("medium", "high"),
             ("low", "medium"), ("high", "medium")]

    all_rows = []
    for train_temp, test_temp in pairs:
        item_id = f"{train_temp}_to_{test_temp}"
        if state.is_done(item_id):
            print(f"[SKIP] {item_id} already done")
            continue

        row = train_on_one_test_on_other(train_temp, test_temp, args.model, config, device)
        all_rows.append(row)
        results.rows = all_rows
        results.save()
        state.mark_completed(item_id)
        state.save()

    # Summary
    if all_rows:
        df = pd.DataFrame(all_rows)
        print("\n" + "=" * 65)
        print("  CROSS-TEMPERATURE GENERALIZATION")
        print("=" * 65)
        print(f"  {'Train -> Test':<20} {'Accuracy':>10} {'F1(AI)':>10}")
        print("  " + "-" * 40)
        for _, row in df.iterrows():
            print(f"  {row['train_temp']:>5} -> {row['test_temp']:<10} "
                  f"{row['test_accuracy']*100:>9.2f}% "
                  f"{row['test_f1_ai']*100:>9.2f}%")
        print(f"\nResults saved.")


if __name__ == "__main__":
    atomic_run(main, "experiment_cross_temp")
