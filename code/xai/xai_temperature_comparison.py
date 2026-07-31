"""
Core XAI Experiment: Compare LIME/SHAP/Attention explanations across temperatures.

For each temperature (low/medium/high), samples ~40 test segments and computes:
  - Faithfulness (probability drop when top-K words masked)
  - LIME-Attention-SHAP agreement (Jaccard)
  - Top-5 most important words
  - Sparsity (Gini index)
  - Sufficiency (probability when only top-K words kept)

Output: results/xai_temperature_results.csv

Usage:
    python xai_temperature_comparison.py
"""
import sys, os, json, re, random, warnings, argparse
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
    MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS, DATA_DIR, RESULTS_DIR,
    SEED, XAI_SAMPLE_PER_TEMP, XAI_SAMPLE_PER_TYPE, DISTORTION_TYPES,
    XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES, MAX_LEN,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run

random.seed(SEED)


def load_model_and_tokenizer(model_key="arabert", checkpoint_dir=None):
    hf_name = MODEL_CHOICES[model_key]
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    if checkpoint_dir and Path(checkpoint_dir).exists():
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, num_labels=2)
        print(f"  Loaded checkpoint: {checkpoint_dir}")
    else:
        # Try results dir for best model
        results_ckpt = RESULTS_DIR / f"ckpt_{model_key}"
        if results_ckpt.exists():
            model = AutoModelForSequenceClassification.from_pretrained(results_ckpt, num_labels=2)
            print(f"  Loaded from: {results_ckpt}")
        else:
            model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=2)
            print(f"  WARNING: using base model (no fine-tuned checkpoint found)")
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def predict_proba(texts, model, tokenizer, device):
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


def run_lime(text, model, tokenizer, device, n_features=10, n_samples=150):
    explainer = LimeTextExplainer(class_names=["Human", "AI"])
    exp = explainer.explain_instance(text, lambda x: predict_proba(x, model, tokenizer, device),
                                      num_features=n_features, num_samples=n_samples, labels=[1])
    weights = exp.as_list(label=1)
    words = [w for w, _ in weights]
    scores = [s for _, s in weights]
    return words, scores


def run_attention(text, model, tokenizer, device):
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=MAX_LEN, padding="max_length").to(device)
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)
    attn = torch.stack(out.attentions).mean(dim=[0, 2])[0].cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    cls_attn = attn[0]
    words, word_scores = [], []
    curr_word, curr_sc = "", []
    for tok, sc in zip(tokens, cls_attn):
        if tok in ["[CLS]", "[SEP]", "[PAD]"]: continue
        if tok.startswith("##"):
            curr_word += tok[2:]
            curr_sc.append(float(sc))
        else:
            if curr_word:
                words.append(curr_word)
                word_scores.append(float(np.mean(curr_sc)))
            curr_word = tok
            curr_sc = [float(sc)]
    if curr_word:
        words.append(curr_word)
        word_scores.append(float(np.mean(curr_sc)))
    return words, word_scores


def run_shap(text, model, tokenizer, device):
    import shap
    def f(x):
        return predict_proba(x, model, tokenizer, device)
    masker = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(f, masker, output_names=["Human", "AI"])
    shap_values = explainer([text])
    tokens = shap_values.data[0]
    scores = shap_values.values[0][:, 1]
    words, word_scores = [], []
    for t, s in zip(tokens, scores):
        clean = str(t).strip()
        if not clean: continue
        words.append(clean)
        word_scores.append(float(s))
    return words, word_scores


def calculate_aopc(text, words, scores, model, tokenizer, device, orig_prob_ai, max_k=10):
    """Calculate Area Over Perturbation Curve (AOPC) - a more robust Faithfulness metric."""
    if not words or not text.strip():
        return 0.0, 0.0
    
    # Sort words by importance
    sorted_words = [w for w, _ in sorted(zip(words, scores), key=lambda x: abs(x[1]), reverse=True)]
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    base_ids = inputs["input_ids"][0].clone()
    tokens = tokenizer.convert_ids_to_tokens(base_ids.tolist())
    
    probs = []
    monotonic_count = 0
    prev_prob = orig_prob_ai
    
    for k in range(1, min(max_k, len(sorted_words)) + 1):
        target_words = set(sorted_words[:k])
        input_ids = base_ids.clone()
        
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
                    if any(mw in current_word or current_word in mw for mw in target_words):
                        for idx in current_word_tokens:
                            input_ids[idx] = tokenizer.mask_token_id
                current_word = tok
                current_word_tokens = [ti]
        
        # Final trailing word
        if current_word:
            if any(mw in current_word or current_word in mw for mw in target_words):
                for idx in current_word_tokens:
                    input_ids[idx] = tokenizer.mask_token_id
        
        with torch.no_grad():
            logits = model(input_ids.unsqueeze(0)).logits
            prob = torch.softmax(logits, dim=1)[0][1].item()
        
        probs.append(orig_prob_ai - prob)
        if prob <= prev_prob:
            monotonic_count += 1
        prev_prob = prob
        
    aopc = np.mean(probs) if probs else 0.0
    monotonicity = (monotonic_count / len(probs)) if probs else 0.0
    return float(aopc * 100), float(monotonicity * 100)

def calculate_sufficiency_auc(text, words, scores, model, tokenizer, device, max_k=10):
    """Calculate the Area Under Curve for Sufficiency (how fast the model recovers prediction)."""
    if not words or not text.strip():
        return 0.0
    
    sorted_words = [w for w, _ in sorted(zip(words, scores), key=lambda x: abs(x[1]), reverse=True)]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    base_ids = inputs["input_ids"][0].clone()
    tokens = tokenizer.convert_ids_to_tokens(base_ids.tolist())
    
    probs = []
    for k in range(1, min(max_k, len(sorted_words)) + 1):
        target_words = set(sorted_words[:k])
        input_ids = base_ids.clone()
        
        # Wordpiece to full word mapping for sufficiency (masking everything EXCEPT top K words)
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
                    # If the word is NOT in the target top K words, mask its tokens
                    if not any(mw in current_word or current_word in mw for mw in target_words):
                        for idx in current_word_tokens:
                            input_ids[idx] = tokenizer.mask_token_id
                current_word = tok
                current_word_tokens = [ti]
        
        # Final trailing word
        if current_word:
            if not any(mw in current_word or current_word in mw for mw in target_words):
                for idx in current_word_tokens:
                    input_ids[idx] = tokenizer.mask_token_id
        
        with torch.no_grad():
            logits = model(input_ids.unsqueeze(0)).logits
            prob = torch.softmax(logits, dim=1)[0][1].item()
        probs.append(prob)
        
    return float(np.mean(probs) * 100)


# Removed old sufficiency in favor of calculate_sufficiency_auc


def jaccard_agreement(words_a, scores_a, words_b, scores_b, top_k=10):
    ta = set(w for w, _ in sorted(zip(words_a, scores_a),
              key=lambda x: abs(x[1]), reverse=True)[:top_k])
    tb = set(w for w, _ in sorted(zip(words_b, scores_b),
              key=lambda x: abs(x[1]), reverse=True)[:top_k])
    inter = len(ta & tb)
    union = len(ta | tb)
    return (inter / union * 100) if union else 100.0


def gini_sparsity(scores):
    if not scores:
        return 0.0
    abs_scores = np.sort(np.abs(scores))
    n = len(abs_scores)
    if n == 0 or np.sum(abs_scores) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float(np.sum((2 * index - n - 1) * abs_scores) / (n * np.sum(abs_scores)))


def analyze_temperature(temp_key, model, tokenizer, device):
    """Run full XAI analysis on one temperature dataset."""
    dataset_path = DATA_DIR / DATASET_TEMPS[temp_key]["file"]
    print(f"\n  [XAI] Temperature: {temp_key} ({dataset_path.name})")

    _, df = load_dataset(dataset_path)
    _, _, test_df = document_level_split(df)

    # Sample: 5 per distortion type + 5 human
    sample = []
    for dt in DISTORTION_TYPES:
        pool = test_df[(test_df["label_int"] == 1) &
                       (test_df["distortion_type"] == dt) &
                       (test_df["text"].str.len() > 30)]
        sample.extend(random.sample(pool.to_dict("records"),
                     min(XAI_SAMPLE_PER_TYPE, len(pool))))
    human_pool = test_df[(test_df["label_int"] == 0) & (test_df["text"].str.len() > 30)]
    sample.extend(random.sample(human_pool.to_dict("records"),
                 min(XAI_SAMPLE_PER_TYPE, len(human_pool))))
    print(f"    Sample: {len(sample)} segments")

    records = []
    for i, seg in enumerate(sample):
        text = seg["text"]
        snippet = text[:40].encode("ascii", errors="replace").decode("ascii")
        print(f"    [{i+1}/{len(sample)}] {seg['label']:6} | {seg.get('distortion_type',''):25} | {snippet}...")

        orig_probs = predict_proba([text], model, tokenizer, device)[0]
        orig_prob_ai = float(orig_probs[1])

        # LIME Metrics
        lime_words, lime_scores = [], []
        lime_faith, lime_mono = 0.0, 0.0
        lime_suff, lime_spars = 0.0, 0.0
        try:
            lime_words, lime_scores = run_lime(text, model, tokenizer, device,
                                                XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES)
            lime_faith, lime_mono = calculate_aopc(text, lime_words, lime_scores, model, tokenizer, device, orig_prob_ai)
            lime_suff = calculate_sufficiency_auc(text, lime_words, lime_scores, model, tokenizer, device)
            lime_spars = gini_sparsity(lime_scores)
        except Exception as e:
            print(f"      LIME error: {e}")

        # Attention Metrics
        attn_words, attn_scores = [], []
        attn_faith, attn_mono = 0.0, 0.0
        attn_suff, attn_spars = 0.0, 0.0
        try:
            attn_words, attn_scores = run_attention(text, model, tokenizer, device)
            attn_faith, attn_mono = calculate_aopc(text, attn_words, attn_scores, model, tokenizer, device, orig_prob_ai)
            attn_suff = calculate_sufficiency_auc(text, attn_words, attn_scores, model, tokenizer, device)
            attn_spars = gini_sparsity(attn_scores)
        except Exception as e:
            print(f"      Attention error: {e}")

        # SHAP Metrics
        shap_words, shap_scores = [], []
        shap_faith, shap_mono = 0.0, 0.0
        shap_suff, shap_spars = 0.0, 0.0
        try:
            shap_words, shap_scores = run_shap(text, model, tokenizer, device)
            shap_faith, shap_mono = calculate_aopc(text, shap_words, shap_scores, model, tokenizer, device, orig_prob_ai)
            shap_suff = calculate_sufficiency_auc(text, shap_words, shap_scores, model, tokenizer, device)
            shap_spars = gini_sparsity(shap_scores)
        except Exception as e:
            print(f"      SHAP error: {e}")

        # Agreements
        if lime_words and attn_words:
            lime_attn_agree = jaccard_agreement(lime_words, lime_scores, attn_words, attn_scores)
        if shap_words and lime_words:
            shap_lime_agree = jaccard_agreement(shap_words, shap_scores, lime_words, lime_scores)
        if shap_words and attn_words:
            shap_attn_agree = jaccard_agreement(shap_words, shap_scores, attn_words, attn_scores)

        records.append({
            "temperature": temp_key,
            "label": seg["label"],
            "distortion_type": seg.get("distortion_type", "none"),
            "predicted": "AI" if orig_prob_ai > 0.5 else "Human",
            "prob_ai": round(orig_prob_ai, 4),
            "lime_faithfulness_aopc": round(lime_faith, 2),
            "attention_faithfulness_aopc": round(attn_faith, 2),
            "shap_faithfulness_aopc": round(shap_faith, 2),
            "lime_monotonicity": round(lime_mono, 2),
            "attention_monotonicity": round(attn_mono, 2),
            "shap_monotonicity": round(shap_mono, 2),
            "lime_sufficiency_auc": round(lime_suff, 2),
            "attention_sufficiency_auc": round(attn_suff, 2),
            "shap_sufficiency_auc": round(shap_suff, 2),
            "lime_sparsity": round(lime_spars, 4),
            "attention_sparsity": round(attn_spars, 4),
            "shap_sparsity": round(shap_spars, 4),
            "lime_attn_agreement": round(lime_attn_agree, 2),
            "shap_lime_agreement": round(shap_lime_agree, 2),
            "shap_attn_agreement": round(shap_attn_agree, 2),
            "lime_top5": " | ".join(lime_words[:5]) if lime_words else "",
            "attn_top5": " | ".join(attn_words[:5]) if attn_words else "",
            "shap_top5": " | ".join(shap_words[:5]) if shap_words else "",
        })

    return records


def main():
    parser = argparse.ArgumentParser(description="XAI Temperature Comparison")
    parser.add_argument("--model", type=str, default="arabert",
                        help="Model key to use")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Optional checkpoint path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model once (shared across all temperatures)
    model, tokenizer, device = load_model_and_tokenizer(args.model, args.checkpoint)
    state = SafeState(f"xai_temp_{args.model}")
    state.load()
    results = ExperimentResult(RESULTS_DIR / f"xai_temperature_results_{args.model}.csv")

    all_records = []
    for temp_key in TEMP_KEYS:
        if state.is_done(temp_key):
            print(f"[SKIP] Temperature {temp_key} already analyzed")
            continue

        records = analyze_temperature(temp_key, model, tokenizer, device)
        all_records.extend(records)
        results.rows = all_records
        results.save()
        state.mark_completed(temp_key)
        state.save()

    # Summary table
    if all_records:
        df = pd.DataFrame(all_records)
        print("\n" + "=" * 75)
        print(f"  XAI TEMPERATURE COMPARISON — {args.model}")
        print("=" * 75)
        summary = df.groupby("temperature").agg({
            "lime_faithfulness_aopc": "mean",
            "lime_monotonicity": "mean",
            "lime_sufficiency_auc": "mean",
            "shap_faithfulness_aopc": "mean",
            "shap_sufficiency_auc": "mean",
            "lime_attn_agreement": "mean",
            "shap_lime_agreement": "mean",
        }).round(2)
        print(summary.to_string())

        # Top words per temperature
        print("\n\n  Top-5 words per temperature (from LIME):")
        for temp in TEMP_KEYS:
            sub = df[df["temperature"] == temp]
            all_words = []
            for w_str in sub["lime_top5"].dropna():
                all_words.extend([w.strip() for w in w_str.split("|") if w.strip()])
            top5 = Counter(all_words).most_common(5)
            print(f"    {temp}: {', '.join(f'{w}({c})' for w, c in top5)}")

        print(f"\nResults saved to: {results.csv_path}")


if __name__ == "__main__":
    atomic_run(main, "xai_temperature_comparison")
