"""
XAI Cross-Model: Compare explanations between AraBERT and CamelBERT on the same dataset.

Same temperature (medium), same test segments, two models.
Measures: faithfulness, agreement, top words per model.

Usage:
    python xai_cross_model.py
"""
import sys, os, warnings, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from collections import Counter

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, PRIMARY_MODELS, DATASET_TEMPS, DATA_DIR, RESULTS_DIR,
    SEED, XAI_SAMPLE_PER_TYPE, DISTORTION_TYPES,
    XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES, MAX_LEN,
)
from data_loader import load_dataset, document_level_split
from run_safe import ExperimentResult, atomic_run

random.seed(SEED)


def load_model(model_key):
    hf_name = MODEL_CHOICES[model_key]
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model_path = RESULTS_DIR / f"ckpt_{model_key}"
    if model_path.exists():
        model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=2)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def make_predict_fn(model, tokenizer, device):
    def predict_proba(texts):
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        all_probs = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i+16]
            inputs = tokenizer(batch, padding=True, truncation=True,
                              max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(all_probs)
    return predict_proba


def faithfulness_token_level(text, words, scores, predict_fn, orig_prob_ai, top_k=5, tokenizer=None, device=None):
    if not words or not text.strip():
        return 0.0
    top_words = set(w for w, _ in sorted(zip(words, scores),
                    key=lambda x: abs(x[1]), reverse=True)[:top_k])
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    input_ids = inputs["input_ids"][0].clone()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    mask_count = 0
    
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
                if any(mw in current_word or current_word in mw for mw in top_words):
                    for idx in current_word_tokens:
                        input_ids[idx] = tokenizer.mask_token_id
                        mask_count += 1
            current_word = tok
            current_word_tokens = [ti]
            
    # Final trailing word
    if current_word:
        if any(mw in current_word or current_word in mw for mw in top_words):
            for idx in current_word_tokens:
                input_ids[idx] = tokenizer.mask_token_id
                mask_count += 1
                
    if mask_count == 0:
        return 0.0
    # Decode masked tokens back to text so predict_fn receives strings
    masked_text = tokenizer.decode(input_ids.tolist(), skip_special_tokens=True)
    new_prob = predict_fn([masked_text])[0][1]
    return float((orig_prob_ai - new_prob) * 100)


def main():
    n_per_type = 300 // (len(DISTORTION_TYPES) + 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test segments from medium dataset
    dataset_path = DATA_DIR / DATASET_TEMPS["medium"]["file"]
    _, df = load_dataset(dataset_path)
    _, _, test_df = document_level_split(df)

    sample = []
    for dt in DISTORTION_TYPES:
        pool = test_df[(test_df["label_int"]==1) & (test_df["distortion_type"]==dt) & (test_df["text"].str.len()>30)]
        sample.extend(random.sample(pool.to_dict("records"), min(n_per_type, len(pool))))
    human_pool = test_df[(test_df["label_int"]==0) & (test_df["text"].str.len()>30)]
    sample.extend(random.sample(human_pool.to_dict("records"), min(n_per_type, len(human_pool))))
    print(f"Sample: {len(sample)} segments")

    results = ExperimentResult(RESULTS_DIR / "xai_cross_model_results.csv")
    all_rows = []

    for model_key in PRIMARY_MODELS:
        print(f"\n--- Model: {model_key} ---")
        model, tokenizer, device = load_model(model_key)
        predict_fn = make_predict_fn(model, tokenizer, device)

        for i, seg in enumerate(sample):
            text = seg["text"]
            print(f"  [{i+1}/{len(sample)}]", end=" ", flush=True)

            orig_prob_ai = predict_fn([text])[0][1]

            try:
                explainer = LimeTextExplainer(class_names=["Human", "AI"])
                exp = explainer.explain_instance(text, predict_fn,
                                                  num_features=XAI_NUM_LIME_FEATURES,
                                                  num_samples=XAI_NUM_LIME_SAMPLES, labels=[1])
                lime_weights = exp.as_list(label=1)
                lime_words = [w for w,_ in lime_weights]
                lime_scores = [s for _,s in lime_weights]
                lime_faith = faithfulness_token_level(text, lime_words, lime_scores, predict_fn, orig_prob_ai, tokenizer=tokenizer)
                print(".", end="", flush=True)
            except Exception as e:
                lime_words, lime_scores, lime_faith = [], [], 0
                print(f"LIME error: {e}")

            try:
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN, padding="max_length").to(device)
                with torch.no_grad():
                    out = model(**inputs, output_attentions=True)
                attn = torch.stack(out.attentions).mean(dim=[0,2])[0].cpu().numpy()
                tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
                cls_attn = attn[0]
                attn_words, attn_scores = [], []
                curr_word, curr_sc = "", []
                for tok, sc in zip(tokens, cls_attn):
                    if tok in ["[CLS]","[SEP]","[PAD]"]: continue
                    if tok.startswith("##"):
                        curr_word += tok[2:]; curr_sc.append(float(sc))
                    else:
                        if curr_word: attn_words.append(curr_word); attn_scores.append(float(np.mean(curr_sc)))
                        curr_word = tok; curr_sc = [float(sc)]
                if curr_word: attn_words.append(curr_word); attn_scores.append(float(np.mean(curr_sc)))
                attn_faith = faithfulness_token_level(text, attn_words, attn_scores, predict_fn, orig_prob_ai, tokenizer=tokenizer)
                print(".", end="", flush=True)
            except Exception as e:
                attn_words, attn_scores, attn_faith = [], [], 0
                print(f"Attn error: {e}")

            try:
                import shap
                masker = shap.maskers.Text(tokenizer)
                explainer = shap.Explainer(predict_fn, masker, output_names=["Human", "AI"])
                shap_values = explainer([text])
                tokens_shap = shap_values.data[0]
                scores_shap = shap_values.values[0][:, 1]
                shap_words, shap_scores = [], []
                for t, s in zip(tokens_shap, scores_shap):
                    clean = str(t).strip()
                    if not clean: continue
                    shap_words.append(clean)
                    shap_scores.append(float(s))
                shap_faith = faithfulness_token_level(text, shap_words, shap_scores, predict_fn, orig_prob_ai, tokenizer=tokenizer)
                print(".", end="", flush=True)
            except Exception as e:
                shap_words, shap_scores, shap_faith = [], [], 0
                print(f"SHAP error: {e}")

            all_rows.append({
                "model": model_key,
                "label": seg["label"],
                "distortion_type": seg.get("distortion_type","none"),
                "prob_ai": round(orig_prob_ai, 4),
                "lime_faithfulness": round(lime_faith, 2),
                "attention_faithfulness": round(attn_faith, 2),
                "shap_faithfulness": round(shap_faith, 2),
                "lime_top5": " | ".join(lime_words[:5]) if lime_words else "",
                "attn_top5": " | ".join(attn_words[:5]) if attn_words else "",
                "shap_top5": " | ".join(shap_words[:5]) if shap_words else "",
            })
            print()

    results.rows = all_rows
    results.save()

    if all_rows:
        df_r = pd.DataFrame(all_rows)
        print("\n" + "=" * 60)
        print("  XAI CROSS-MODEL COMPARISON")
        print("=" * 60)
        summary = df_r.groupby("model").agg({
            "lime_faithfulness": "mean",
            "attention_faithfulness": "mean",
            "shap_faithfulness": "mean",
        }).round(2)
        print(summary.to_string())

        # Top words per model
        for mk in PRIMARY_MODELS:
            sub = df_r[df_r["model"] == mk]
            all_w = []
            for w_str in sub["lime_top5"].dropna():
                all_w.extend([w.strip() for w in w_str.split("|") if w.strip()])
            top5 = Counter(all_w).most_common(5)
            print(f"\n  {mk} top-5 LIME words: {[w for w,_ in top5]}")


if __name__ == "__main__":
    atomic_run(main, "xai_cross_model")
