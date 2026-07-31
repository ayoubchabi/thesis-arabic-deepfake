"""
XAI Stability: Run LIME N times with different seeds on the same text.
Measures how consistent the explanations are.

Usage:
    python xai_stability.py
"""
import sys, os, warnings, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, DATASET_TEMPS, DATA_DIR, RESULTS_DIR,
    XAI_STABILITY_RUNS, XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES, MAX_LEN,
)
from data_loader import load_dataset, document_level_split
from run_safe import ExperimentResult, atomic_run


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_key = "arabert"
    hf_name = MODEL_CHOICES[model_key]
    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    model_path = RESULTS_DIR / f"ckpt_{model_key}"
    if model_path.exists():
        model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=2)
    model.eval().to(device)

    def predict_fn(texts):
        if isinstance(texts, np.ndarray): texts = texts.tolist()
        all_probs = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i+16]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(all_probs)

    # Load 3 test AI segments
    _, full_df = load_dataset(DATA_DIR / DATASET_TEMPS["medium"]["file"])
    _, _, test_df = document_level_split(full_df)
    test_segments = test_df[test_df["label_int"]==1]["text"].sample(min(3, (test_df["label_int"]==1).sum()),
                                                                     random_state=42).tolist()

    results = ExperimentResult(RESULTS_DIR / "xai_stability_results.csv")
    rows = []

    for seg_idx, text in enumerate(test_segments):
        print(f"\nSegment {seg_idx+1}")
        for run in range(XAI_STABILITY_RUNS):
            seed = run * 100
            try:
                explainer = LimeTextExplainer(class_names=["Human", "AI"], random_state=seed)
                exp = explainer.explain_instance(text, predict_fn,
                                                  num_features=XAI_NUM_LIME_FEATURES,
                                                  num_samples=XAI_NUM_LIME_SAMPLES, labels=[1])
                weights = exp.as_list(label=1)
                words = [w for w, _ in weights]
                top5 = set(words[:5])
                rows.append({
                    "segment": seg_idx,
                    "run": run,
                    "seed": seed,
                    "top5_words": " | ".join(words[:5]),
                })
                print(f"  Run {run+1}: {words[:3]}...")
            except Exception as e:
                print(f"  Run {run+1} error: {e}")

    results.rows = rows
    results.save()

    # Stability metric: Jaccard between runs for each segment
    df_r = pd.DataFrame(rows)
    if not df_r.empty:
        print(f"\nStability (Jaccard between runs):")
        for seg_id in df_r["segment"].unique():
            sub = df_r[df_r["segment"] == seg_id]
            pairs = []
            for i in range(len(sub)):
                for j in range(i+1, len(sub)):
                    set_i = set(sub.iloc[i]["top5_words"].split(" | "))
                    set_j = set(sub.iloc[j]["top5_words"].split(" | "))
                    jac = len(set_i & set_j) / len(set_i | set_j) * 100 if set_i | set_j else 100
                    pairs.append(jac)
            avg_jac = np.mean(pairs) if pairs else 0
            print(f"  Segment {seg_id}: avg Jaccard = {avg_jac:.1f}%")


if __name__ == "__main__":
    atomic_run(main, "xai_stability")
