"""
Error analysis per temperature: compare FP/FN patterns across temp variants.

Usage:
    python experiment_errors_by_temp.py
"""
import sys, os, warnings, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from transformers import AutoTokenizer, AutoModelForSequenceClassification

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS, DATA_DIR, RESULTS_DIR, MAX_LEN
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, atomic_run


def main():
    parser = argparse.ArgumentParser(description="Errors per temperature")
    parser.add_argument("--model", type=str, default="arabert")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_name = MODEL_CHOICES[args.model]
    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    # Try loading fine-tuned model from results
    model_path = RESULTS_DIR / f"ckpt_{args.model}"
    if model_path.exists():
        model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
        print(f"Loaded fine-tuned model from {model_path}")
    else:
        model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=2)
        print("WARNING: using base model")
    model.eval()
    model.to(device)

    results = ExperimentResult(RESULTS_DIR / f"errors_by_temp_{args.model}.csv")
    all_rows = []

    for temp_key in TEMP_KEYS:
        dataset_path = DATA_DIR / DATASET_TEMPS[temp_key]["file"]
        print(f"\n--- {temp_key} ({dataset_path.name}) ---")
        _, df = load_dataset(dataset_path)
        _, _, test_df = document_level_split(df)

        fps, fns = [], []
        all_preds = []
        for _, row in test_df.iterrows():
            inputs = tokenizer(row["text"], return_tensors="pt",
                              truncation=True, max_length=MAX_LEN, padding=True).to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
            pred = torch.argmax(logits, dim=1).item()
            true = row["label_int"]
            all_preds.append(pred)

            if pred != true:
                err = {
                    "temperature": temp_key,
                    "true_label": "Human" if true == 0 else "AI",
                    "predicted": "AI" if pred == 1 else "Human",
                    "error_type": "FP" if true == 0 and pred == 1 else "FN",
                    "distortion_type": row.get("distortion_type", "none"),
                    "difficulty": row.get("difficulty", "none"),
                    "domain": row.get("domain", "unknown"),
                    "text": row["text"][:200],
                }
                fps.append(err) if err["error_type"] == "FP" else fns.append(err)

        acc = accuracy_score(test_df["label_int"].values, all_preds)
        print(f"  Test segs: {len(test_df)} | FP: {len(fps)} | FN: {len(fns)} | Acc: {acc*100:.2f}%")

        for err in fps + fns:
            all_rows.append(err)

    results.rows = all_rows
    results.save()
    print(f"\nSaved: {results.csv_path}")

    # Summary
    if all_rows:
        df_r = pd.DataFrame(all_rows)
        print("\nErrors by temperature:")
        summary = df_r.groupby(["temperature", "error_type"]).size().unstack(fill_value=0)
        print(summary.to_string())


if __name__ == "__main__":
    atomic_run(main, "experiment_errors_by_temp")
