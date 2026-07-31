"""
K=5 Stratified Group K-Fold Cross-Validation.

Uses document-level folds (no segment leakage between train/val).
Reports mean + std for all metrics across 5 folds.

Usage:
    python experiment_cv.py --model arabert --dataset medium
    python experiment_cv.py --model camelbert-msa --dataset medium --config best_reg
"""
import sys, os, warnings, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback, set_seed
)
from datasets import Dataset

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, DATASET_TEMPS, TUNING_GRID, DATA_DIR, RESULTS_DIR,
    SEED, MAX_LEN, NUM_LABELS, BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL,
    NUM_EPOCHS, WARMUP_RATIO, EARLY_STOP_PATIENCE, LOGGING_STEPS,
)
from data_loader import load_dataset, kfold_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run


def train_and_evaluate(train_df, val_df, model_key, config, fold, device):
    hf_name = MODEL_CHOICES[model_key]
    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    for name, split_df in [("train", train_df), ("val", val_df)]:
        ds = Dataset.from_pandas(
            split_df[["text", "label_int"]].rename(columns={"label_int": "labels"})
        )
        ds = ds.map(tokenize_fn, batched=True, batch_size=64)
        ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        if name == "train":
            train_ds = ds
        else:
            val_ds = ds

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
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_ai": f1_score(labels, preds, pos_label=1, zero_division=0),
            "f1_human": f1_score(labels, preds, pos_label=0, zero_division=0),
        }

    n_steps = (len(train_ds) // BATCH_SIZE_TRAIN) * NUM_EPOCHS
    warmup = int(WARMUP_RATIO * n_steps)

    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / f"cv_fold{fold}"),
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
        fp16=torch.cuda.is_available(),
        report_to="none",
        save_total_limit=1,
    )

    trainer = WeightedTrainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    trainer.train()

    # Evaluate on val set (held-out fold)
    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = val_df["label_int"].values
    y_proba = torch.softmax(torch.tensor(preds.predictions), dim=-1).numpy()

    return {
        "fold": fold,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_ai": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "f1_human": round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "precision_ai": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "recall_ai": round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "auc_roc": round(roc_auc_score(y_true, y_proba[:, 1]), 4) if len(np.unique(y_true)) > 1 else 0,
        "val_size": len(val_df),
        "val_ai_count": int((val_df["label_int"] == 1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="K=5 Cross-Validation")
    parser.add_argument("--model", type=str, default="arabert")
    parser.add_argument("--dataset", type=str, default="medium")
    parser.add_argument("--config", type=str, default="default")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    config = next(c for c in TUNING_GRID if c["name"] == args.config)
    dataset_path = DATA_DIR / DATASET_TEMPS[args.dataset]["file"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"K={args.folds} CV | Model: {args.model} | Dataset: {args.dataset} | Config: {args.config}")

    _, df = load_dataset(dataset_path)
    state = SafeState(f"cv_{args.model}_{args.dataset}_{args.config}")
    state.load()
    results = ExperimentResult(RESULTS_DIR / f"cv_results_{args.model}_{args.dataset}.csv")

    fold_results = []
    for fold_idx, train_df, val_df in kfold_split(df, args.folds):
        item_id = f"fold{fold_idx}"
        if state.is_done(item_id):
            print(f"[SKIP] Fold {fold_idx} already completed")
            continue

        print(f"\n--- Fold {fold_idx+1}/{args.folds} ---")
        result = train_and_evaluate(train_df, val_df, args.model, config, fold_idx, device)
        fold_results.append(result)
        results.rows = fold_results
        results.save()
        state.mark_completed(item_id)
        state.save()

    # Summary
    if fold_results:
        df_res = pd.DataFrame(fold_results)
        print("\n" + "=" * 60)
        print(f"  K={args.folds} CV Summary")
        print("=" * 60)
        for col in ["accuracy", "f1_ai", "f1_human", "auc_roc"]:
            vals = df_res[col].values * 100
            print(f"  {col:15}  {vals.mean():.2f} ± {vals.std():.2f}  (range: {vals.min():.2f} - {vals.max():.2f})")
            # Save mean ± std
        mean_std = {}
        for col in ["accuracy", "f1_ai", "f1_human", "precision_ai", "recall_ai", "auc_roc"]:
            vals = df_res[col].values
            mean_std[f"{col}_mean"] = round(float(vals.mean()), 4)
            mean_std[f"{col}_std"] = round(float(vals.std()), 4)
        mean_std["n_folds"] = len(fold_results)
        mean_std["model"] = args.model
        mean_std["dataset"] = args.dataset
        mean_std["config"] = args.config
        pd.DataFrame([mean_std]).to_csv(RESULTS_DIR / f"cv_summary_{args.model}_{args.dataset}.csv",
                                         index=False, encoding="utf-8-sig")
        print(f"\nSummary saved.")


if __name__ == "__main__":
    atomic_run(main, "experiment_cv")
