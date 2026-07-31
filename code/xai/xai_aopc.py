"""
AOPC (Area Over the Perturbation Curve) — standard XAI evaluation metric.

Measures how much the model's prediction probability drops as we progressively mask
the top-K most important words. Higher AOPC = more faithful explanations.

Usage:
    python xai_aopc.py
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
    SEED, XAI_SAMPLE_PER_TYPE, DISTORTION_TYPES,
    XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES, XAI_AOPC_STEPS, MAX_LEN,
)
from data_loader import load_dataset, document_level_split
from run_safe import ExperimentResult, atomic_run

random.seed(SEED)


def compute_aopc(text, words, scores, predict_fn, tokenizer, n_steps=20):
    if not words:
        return 0.0
    sorted_pairs = sorted(zip(words, scores), key=lambda x: abs(x[1]), reverse=True)
    top_words = [w for w, _ in sorted_pairs[:n_steps]]

    orig_probs = predict_fn([text])[0]
    orig_prob_ai = orig_probs[1]

    aopc = 0.0
    for k in range(1, n_steps + 1):
        mask_set = set(top_words[:k])
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
        input_ids = inputs["input_ids"][0].clone()
        tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
        
        # Wordpiece to full word mapping
        current_word = ""
        current_word_tokens = []
        for ti, tok in enumerate(tokens):
            if tok in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            
            if tok.startswith("##"):
                current_word += tok[2:]
                current_word_tokens.append(ti)
            else:
                # Check previous word
                if current_word:
                    if any(mw in current_word or current_word in mw for mw in mask_set):
                        for idx in current_word_tokens:
                            input_ids[idx] = tokenizer.mask_token_id
                current_word = tok
                current_word_tokens = [ti]
                
        # Final trailing word
        if current_word:
            if any(mw in current_word or current_word in mw for mw in mask_set):
                for idx in current_word_tokens:
                    input_ids[idx] = tokenizer.mask_token_id
                    
        # Decode masked tokens back to text so predict_fn receives strings
        masked_text = tokenizer.decode(input_ids.tolist(), skip_special_tokens=True)
        new_probs = predict_fn([masked_text])[0]
        aopc += (orig_prob_ai - new_probs[1])
    return float(aopc / n_steps * 100)  # Percentage points


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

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
        if isinstance(texts, torch.Tensor): texts = [tokenizer.decode(t.tolist(), skip_special_tokens=True)]
        all_probs = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i+16]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(all_probs)

    dataset_path = DATA_DIR / DATASET_TEMPS["medium"]["file"]
    _, df = load_dataset(dataset_path)
    _, _, test_df = document_level_split(df)

    sample = random.sample(test_df[test_df["label_int"]==1].to_dict("records"),
                           min(20, (test_df["label_int"]==1).sum()))
    print(f"AOPC on {len(sample)} AI segments...")

    results = ExperimentResult(RESULTS_DIR / "xai_aopc_results.csv")
    rows = []

    for i, seg in enumerate(sample):
        text = seg["text"]
        print(f"  [{i+1}/{len(sample)}]", end=" ", flush=True)

        try:
            explainer = LimeTextExplainer(class_names=["Human", "AI"])
            exp = explainer.explain_instance(text, predict_fn,
                                              num_features=XAI_NUM_LIME_FEATURES,
                                              num_samples=XAI_NUM_LIME_SAMPLES, labels=[1])
            weights = exp.as_list(label=1)
            w = [x[0] for x in weights]
            s_vals = [x[1] for x in weights]

            aopc_value = compute_aopc(text, w, s_vals, predict_fn, tokenizer, XAI_AOPC_STEPS)
            rows.append({"segment": i, "distortion_type": seg.get("distortion_type","none"),
                         "aopc": round(aopc_value, 2)})
            print(f" AOPC={aopc_value:.2f}%")
        except Exception as e:
            print(f" error: {e}")

    results.rows = rows
    results.save()

    if rows:
        df_r = pd.DataFrame(rows)
        print(f"\nAOPC mean: {df_r['aopc'].mean():.2f}% ± {df_r['aopc'].std():.2f}%")
        print(f"AOPC by distortion:")
        print(df_r.groupby("distortion_type")["aopc"].agg(["mean", "std", "count"]).round(2).to_string())


if __name__ == "__main__":
    atomic_run(main, "xai_aopc")
