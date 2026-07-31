"""
Multi-seed reproducibility experiment.
Same config, 3 different seeds: 42, 123, 456.
Reports mean ± std across seeds.

Usage:
    python experiment_multi_seed.py
    python experiment_multi_seed.py --seeds 42,123,456,789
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
    MODEL_CHOICES, DATASET_TEMPS, TUNING_GRID, DATA_DIR, RESULTS_DIR,
    MAX_LEN, NUM_LABELS, BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL,
    NUM_EPOCHS, WARMUP_RATIO, EARLY_STOP_PATIENCE, LOGGING_STEPS,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, atomic_run


def run_seed(seed, model_key, dataset_key, config, device):
    hf_name = MODEL_CHOICES[model_key]
    config_name = config["name"]
    dataset_path = DATA_DIR / DATASET_TEMPS[dataset_key]["file"]

    print(f"\n  Seed={seed} | {model_key} | {dataset_key} | {config_name}")
    set_seed(seed)

    _, df = load_dataset(dataset_path)
    train_df, val_df, test_df = document_level_split(df, seed=seed)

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
        return {"accuracy": accuracy_score(labels, preds),
                "f1_ai": f1_score(labels, preds, pos_label=1)}

    n_steps = (len(datasets["train"]) // BATCH_SIZE_TRAIN) * NUM_EPOCHS
    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / f"ckpt_seed{seed}"),
        eval_strategy="epoch", save_strategy="epoch",
        learning_rate=config["lr"],
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=config["wd"],
        warmup_steps=int(WARMUP_RATIO * n_steps),
        load_best_model_at_end=True,
        metric_for_best_model="f1_ai", greater_is_better=True,
        logging_steps=LOGGING_STEPS, seed=seed,
        fp16=torch.cuda.is_available(), report_to="none",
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

    # Loss from last log entry
    final_train_loss = None
    for entry in reversed(trainer.state.log_history):
        if "loss" in entry and "eval_loss" not in entry:
            final_train_loss = entry["loss"]
            break
    final_val_loss = None
    for entry in reversed(trainer.state.log_history):
        if "eval_loss" in entry:
            final_val_loss = entry["eval_loss"]
            break

    return {
        "seed": seed, "model": model_key, "dataset": dataset_key,
        "config": config_name,
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "test_f1_ai": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "train_loss": round(final_train_loss, 4) if final_train_loss else None,
        "val_loss": round(final_val_loss, 4) if final_val_loss else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-seed experiment")
    parser.add_argument("--model", type=str, default="arabert")
    parser.add_argument("--dataset", type=str, default="medium")
    parser.add_argument("--config", type=str, default="default")
    parser.add_argument("--seeds", type=str, default="42,123,456")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = next(c for c in TUNING_GRID if c["name"] == args.config)
    name_short = f"multiseed_{args.model}_{args.dataset}_{args.config}"
    state = SafeState(name_short)
    state.load()
    results = ExperimentResult(RESULTS_DIR / f"multi_seed_results_{args.model}.csv")

    all_rows = []
    for seed in seeds:
        item_id = f"seed{seed}"
        if state.is_done(item_id):
            print(f"[SKIP] seed {seed}")
            continue
        row = run_seed(seed, args.model, args.dataset, config, device)
        all_rows.append(row)
        results.rows = all_rows
        results.save()
        state.mark_completed(item_id)
        state.save()

    # Summary
    if all_rows:
        df = pd.DataFrame(all_rows)
        print("\n" + "=" * 50)
        print(f"  MULTI-SEED SUMMARY ({args.model}, {args.dataset}, {args.config})")
        print("=" * 50)
        for col in ["test_accuracy", "test_f1_ai"]:
            vals = df[col].values * 100
            print(f"  {col:15}  {vals.mean():.2f} ± {vals.std():.2f}")
        print(f"\nResults saved.")


if __name__ == "__main__":
    atomic_run(main, "experiment_multi_seed")
