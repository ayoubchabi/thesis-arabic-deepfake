"""
Evaluate the best model on all temperature datasets.

Saves per-segment predictions CSVs that plotting_v2.py uses
for Confusion Matrix, ROC Curve, and Per-Distortion F1.

Usage:
    python evaluate_best.py
    python evaluate_best.py --model arabert --config default
"""
import sys, os, warnings, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, classification_report
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS, TUNING_GRID,
    DATA_DIR, RESULTS_DIR, SEED, MAX_LEN, NUM_LABELS,
    BATCH_SIZE_EVAL, DISTORTION_TYPES,
)
from data_loader import load_dataset, document_level_split
from run_safe import atomic_run


def find_best_checkpoint(model_key, dataset_key, config_name):
    """Find the best checkpoint directory from tuning results."""
    suffix = f"{model_key}_{dataset_key}_{config_name}"
    ckpt_base = RESULTS_DIR / f"ckpt_{suffix}"
    
    def has_weights(path):
        return (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()
        
    if ckpt_base.exists():
        # load_best_model_at_end saves the best model directly in ckpt_base
        if has_weights(ckpt_base):
            return ckpt_base
            
        # HuggingFace saves checkpoints as checkpoint-XXX subdirs
        subdirs = sorted(ckpt_base.glob("checkpoint-*"),
                        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0)
        
        # Find the latest subdir that actually has weights
        for subdir in reversed(subdirs):
            if has_weights(subdir):
                return subdir
                
        return ckpt_base
        
    # Fallback: try just the model key
    fallback = RESULTS_DIR / f"ckpt_{model_key}"
    if fallback.exists() and has_weights(fallback):
        return fallback
    return None


def evaluate_on_dataset(model, tokenizer, test_df, device):
    """Run inference and return predictions DataFrame."""
    model.eval()
    all_probs = []

    # Batch inference
    texts = test_df["text"].tolist()
    for i in range(0, len(texts), BATCH_SIZE_EVAL):
        batch = texts[i:i + BATCH_SIZE_EVAL]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)

    y_proba = np.vstack(all_probs)
    y_pred = np.argmax(y_proba, axis=1)
    y_true = test_df["label_int"].values

    result_df = test_df.copy()
    result_df["predicted"] = y_pred
    result_df["prob_human"] = y_proba[:, 0]
    result_df["prob_ai"] = y_proba[:, 1]
    result_df["confidence"] = np.max(y_proba, axis=1)
    result_df["correct"] = (y_pred == y_true).astype(int)

    return result_df, y_true, y_pred, y_proba


def main():
    parser = argparse.ArgumentParser(description="Evaluate best model")
    parser.add_argument("--model", type=str, default="arabert")
    parser.add_argument("--config", type=str, default="default")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    hf_name = MODEL_CHOICES[args.model]
    config = next(c for c in TUNING_GRID if c["name"] == args.config)

    for temp_key in TEMP_KEYS:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {args.model} / {args.config} on T={temp_key}")
        print(f"{'='*60}")

        # Find checkpoint
        ckpt = find_best_checkpoint(args.model, temp_key, args.config)
        if ckpt and ckpt.exists():
            model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=NUM_LABELS)
            print(f"  Loaded checkpoint: {ckpt}")
        else:
            model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=NUM_LABELS)
            print(f"  WARNING: No checkpoint found, using base model")
        model.to(device)

        tokenizer = AutoTokenizer.from_pretrained(hf_name)

        # Load and split
        dataset_path = DATA_DIR / DATASET_TEMPS[temp_key]["file"]
        if not dataset_path.exists():
            print(f"  [SKIP] {dataset_path.name} not found")
            continue

        _, df = load_dataset(dataset_path)
        _, _, test_df = document_level_split(df)

        # Evaluate
        result_df, y_true, y_pred, y_proba = evaluate_on_dataset(
            model, tokenizer, test_df, device)

        # Save predictions
        out_path = RESULTS_DIR / f"predictions_{args.model}_{temp_key}.csv"
        result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  Saved: {out_path}")

        # Print classification report
        print(f"\n  Classification Report (T={temp_key}):")
        print(classification_report(y_true, y_pred, target_names=["Human", "AI"]))

        # Per-distortion F1
        dist_rows = []
        for dt in DISTORTION_TYPES:
            mask = (result_df["distortion_type"] == dt) & (result_df["label_int"] == 1)
            n = mask.sum()
            if n == 0:
                continue
            sub = result_df[mask | (result_df["label_int"] == 0)]
            f1 = f1_score(sub["label_int"], sub["predicted"], pos_label=1, zero_division=0)
            dist_rows.append({"distortion": dt, "f1_ai": round(f1, 4), "n_ai": int(n)})
            print(f"    {dt:<30} F1={f1:.3f}  n={n}")

        pd.DataFrame(dist_rows).to_csv(
            RESULTS_DIR / f"per_distortion_f1_{args.model}_{temp_key}.csv",
            index=False, encoding="utf-8-sig")

        del model
        torch.cuda.empty_cache()

    print(f"\nDone! Predictions saved to {RESULTS_DIR}")


if __name__ == "__main__":
    atomic_run(main, "evaluate_best")
