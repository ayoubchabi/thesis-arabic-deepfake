"""
XAI Evaluation with NAOPC + Integrated Gradients + Cross-Method Consensus.

Evaluates all trained LoRA models using:
  - LIME (top-10 features, 5 seeds for stability)
  - SHAP (KernelSHAP, 50 background samples)
  - Integrated Gradients (Captum, 50 steps) [more stable for transformers]
  - Attention (raw [CLS] attention weights)

Faithfulness metrics:
  - NAOPC (Normalized AOPC) [Edin et al. 2025 ACL] — fixes misleading raw AOPC
  - Stability (Spearman rank correlation across seeds/methods)
  - Cross-method consensus [Shukla 2025]

Usage:
    python run_xai_eval.py
"""
import sys, os, json, warnings, gc, random, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import torch
import torch.nn as nn

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

from captum.attr import IntegratedGradients
import lime
import lime.lime_text

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS,
    DATA_DIR, RESULTS_DIR,
    SEED, MAX_LEN, NUM_LABELS, XAI_SAMPLE_PER_TEMP,
    XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES,
    XAI_STABILITY_RUNS, XAI_AOPC_STEPS,
    XAI_BACKGROUND_SHAP, XAI_IG_STEPS, XAI_SEED_VALUES,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SAMPLES_PER_TEMP = XAI_SAMPLE_PER_TEMP
N_LIME_FEATURES = XAI_NUM_LIME_FEATURES
N_LIME_SAMPLES = XAI_NUM_LIME_SAMPLES
N_STABILITY_SEEDS = XAI_STABILITY_RUNS
N_AOPC_STEPS = XAI_AOPC_STEPS
N_BACKGROUND_SHAP = XAI_BACKGROUND_SHAP
N_IG_STEPS = XAI_IG_STEPS
SEED_VALUES = XAI_SEED_VALUES


def get_checkpoint_dirs():
    """Discover all trained LoRA checkpoint directories."""
    ckpts = []
    for d in Path(".").iterdir():
        if d.is_dir() and d.name.startswith("ckpt_"):
            ckpts.append(d)
    return sorted(ckpts)


def parse_ckpt_name(name: str) -> dict:
    """Parse checkpoint dir name into variant, temperature, lora_r, seed.

    Naming patterns (all start with 'ckpt_'):
      lora_arabert_{temp}_lora_r{N}_seed{N}          -> variant='lora'
      smart_lora_arabert_{temp}_lora_r{N}_seed{N}     -> variant='smart'
      mixed_arabert_lora_r{N}_seed{N}                 -> variant='mixed'
      contrastive_arabert_seed{N}                      -> variant='contrastive'
    """
    raw = name.replace("ckpt_", "")
    parts = raw.split("_")
    # Contrastive: ['contrastive', 'arabert', 'seedN']
    if parts[0] == "contrastive":
        seed = int(parts[2].replace("seed", ""))
        return {"variant": "contrastive", "temperature": "mixed", "lora_r": 0, "seed": seed}
    # Mixed: ['mixed', 'arabert', 'lora', 'rN', 'seedN']
    if parts[0] == "mixed":
        r = int(parts[3].replace("r", ""))
        seed = int(parts[4].replace("seed", ""))
        return {"variant": "mixed", "temperature": "mixed", "lora_r": r, "seed": seed}
    # Standard LoRA: ['lora', 'arabert', '{temp}', 'lora', 'rN', 'seedN']
    if parts[0] == "lora":
        return {"variant": "lora", "temperature": parts[2],
                "lora_r": int(parts[4].replace("r", "")), "seed": int(parts[5].replace("seed", ""))}
    # SMART LoRA: ['smart', 'lora', 'arabert', '{temp}', 'lora', 'rN', 'seedN']
    if parts[0] == "smart":
        return {"variant": "smart", "temperature": parts[3],
                "lora_r": int(parts[5].replace("r", "")), "seed": int(parts[6].replace("seed", ""))}
    raise ValueError(f"Unknown checkpoint naming pattern: {name}")


def load_model_from_ckpt(ckpt_dir):
    """Load LoRA adapter, merge with base, return model + tokenizer."""
    name = ckpt_dir.name
    # Trainer saves inside checkpoint-N/ subdir; use that for PEFT loading
    subs = sorted(
        (s for s in ckpt_dir.iterdir() if s.is_dir() and s.name.startswith("checkpoint-")),
        key=lambda s: int(s.name.split("-")[-1])
    )
    load_path = subs[-1] if subs else ckpt_dir  # pick highest step (last/best)

    # Detect base model from PEFT adapter_config.json; fall back to arabert
    model_key = "arabert"
    adapter_cfg = load_path / "adapter_config.json"
    if adapter_cfg.exists():
        try:
            cfg_data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
            base_model = cfg_data.get("base_model_name_or_path", "")
            for key, hf in MODEL_CHOICES.items():
                if hf == base_model:
                    model_key = key
                    break
        except Exception:
            pass
    hf_name = MODEL_CHOICES[model_key]

    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    base = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=NUM_LABELS,
        id2label={0: "Human", 1: "AI"}, label2id={"Human": 0, "AI": 1},
    ).to(DEVICE)

    try:
        model = PeftModel.from_pretrained(base, str(load_path))
        model = model.merge_and_unload()
    except Exception as e:
        print(f"  [WARN] PEFT load failed, using base model: {e}")
        model = base
    model.eval()
    return model, tokenizer, name


def get_sample_segments():
    """Select balanced test segments across temps and labels."""
    samples = {"texts": [], "labels": [], "source": []}
    for temp in TEMP_KEYS:
        path = DATA_DIR / DATASET_TEMPS[temp]["file"]
        _, df = load_dataset(path)
        _, _, test_df = document_level_split(df)
        ai_samples = test_df[test_df["label_int"] == 1].sample(
            min(N_SAMPLES_PER_TEMP, (test_df["label_int"] == 1).sum()),
            random_state=SEED
        )
        human_samples = test_df[test_df["label_int"] == 0].sample(
            min(N_SAMPLES_PER_TEMP, (test_df["label_int"] == 0).sum()),
            random_state=SEED
        )
        for _, row in pd.concat([ai_samples, human_samples]).iterrows():
            samples["texts"].append(row["text"])
            samples["labels"].append(row["label_int"])
            samples["source"].append(temp)
    return samples


def compute_lime(model, tokenizer, text, label, seed=42):
    """LIME explanation with fixed seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    class_names = ["Human", "AI"]

    def predictor(texts):
        results = []
        for t in texts:
            enc = tokenizer(t, padding="max_length", truncation=True,
                           max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out = model(**enc)
                probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
            results.append(probs[0])
        return np.array(results)

    explainer = lime.lime_text.LimeTextExplainer(class_names=class_names, random_state=seed)
    exp = explainer.explain_instance(text, predictor, num_features=N_LIME_FEATURES,
                                     num_samples=N_LIME_SAMPLES)
    return {w: s for w, s in exp.as_list()}


def compute_shap(model, tokenizer, texts, text_idx):
    """SHAP explanation using background samples."""
    background = texts[:N_BACKGROUND_SHAP] if len(texts) > N_BACKGROUND_SHAP else texts
    text = texts[text_idx]

    def predictor(x):
        enc = tokenizer(x.tolist() if hasattr(x, 'tolist') else x,
                       padding=True, truncation=True, max_length=MAX_LEN,
                       return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits
        return logits.cpu().numpy()

    try:
        import shap
        masker = shap.maskers.Text(tokenizer)
        explainer = shap.Explainer(predictor, masker, output_names=["Human", "AI"])
        shap_values = explainer([text], max_evals=500)
        # Use SHAP's own token segmentation to avoid mismatch with text.split()
        shap_tokens = shap_values.data[0]
        scores = shap_values.values[0, :, 1] if shap_values.values.ndim > 2 else shap_values.values[0]
        if scores.ndim > 1:
            scores = np.mean(scores, axis=-1)
        n = min(len(shap_tokens), len(scores))
        return {tok.strip(): float(s) for tok, s in zip(shap_tokens[:n], scores[:n]) if tok.strip()}
    except Exception as e:
        print(f"  [WARN] SHAP failed for text: {e}")
        return {}


def compute_integrated_gradients(model, tokenizer, text, label):
    """Integrated Gradients via Captum [Sundararajan et al. 2017].

    Uses inputs_embeds instead of input_ids so Captum can compute
    gradients w.r.t. a continuous input tensor (embedding layer
    expects Long indices, which break the autograd graph).
    """
    model.zero_grad()
    enc = tokenizer(text, return_tensors="pt").to(DEVICE)
    emb_layer = model.get_input_embeddings()
    input_ids = enc["input_ids"]

    input_embeds = emb_layer(input_ids).detach().requires_grad_(True)
    baseline_embeds = torch.zeros_like(input_embeds)

    def forward_func(embeds):
        return model(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits

    ig = IntegratedGradients(forward_func)
    attributions = ig.attribute(input_embeds, baselines=baseline_embeds,
                                n_steps=N_IG_STEPS, target=label,
                                internal_batch_size=32)
    # attributions: (1, seq_len, hidden_dim) — sum over hidden dim → per-token
    attr = attributions.squeeze(0).sum(dim=-1).detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
    word_attr = {}
    for tok, a in zip(tokens, attr):
        word = tok.replace("##", "")
        if word in word_attr:
            word_attr[word] += a
        else:
            word_attr[word] = a
    return word_attr


def compute_attention(model, tokenizer, text):
    """Attention-based attribution using [CLS] attention weights."""
    enc = tokenizer(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**enc, output_attentions=True)
    # Average attention across all heads in last layer
    attn = outputs.attentions[-1].mean(dim=1).squeeze(0)  # [seq_len, seq_len]
    cls_attn = attn[0, :].cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"].squeeze(0))
    word_attr = {}
    for tok, a in zip(tokens, cls_attn):
        word = tok.replace("##", "")
        if word in word_attr:
            word_attr[word] = max(word_attr[word], a)
        else:
            word_attr[word] = a
    return word_attr


def compute_naopc(model, tokenizer, text, label, attributions, n_steps=N_AOPC_STEPS):
    """Normalized AOPC [Edin et al. 2025 ACL].

    NAOPC = (AOPC - AOPC_random) / (AOPC_optimal - AOPC_random)
    where:
      - AOPC: area over perturbation curve (remove top-k features)
      - AOPC_random: same but remove random features
      - AOPC_optimal: same but remove bottom-k features (should hurt least)

    NAOPC=1 means perfect faithfulness, NAOPC=0 means random, NAOPC<0 means misleading.
    """
    # Use original text words for perturbation (not attribution keys, which
    # may be WordPiece tokens for IG/Attention and would produce broken text).
    words = text.split()
    if not words:
        return 0.0

    # Map attribution scores to original words; unmatched words get score 0
    word_scores = []
    for w in words:
        if w in attributions:
            word_scores.append(abs(attributions[w]))
        else:
            # Fuzzy match for WordPiece / sub-word attribution keys
            best = 0.0
            for attr_key, attr_val in attributions.items():
                if attr_key in w or w in attr_key:
                    best = max(best, abs(attr_val))
            word_scores.append(best)
    word_scores = np.array(word_scores)

    if word_scores.sum() == 0:
        return 0.0
    probs = word_scores / (word_scores.sum() + 1e-10)

    def pred_prob(text_tokens):
        t = " ".join(text_tokens)
        enc = tokenizer(t, padding="max_length", truncation=True,
                       max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits
        return torch.softmax(logits, dim=-1)[0, label].item()

    original_prob = pred_prob(words)

    def compute_auc(order_fn, descending=True):
        ordered = sorted(zip(words, probs), key=lambda x: order_fn(x[1]), reverse=descending)
        ordered_words = [w for w, _ in ordered]
        probs_list = [original_prob]
        for k in range(1, n_steps + 1):
            n_remove = max(1, int(len(ordered_words) * k / n_steps))
            kept = ordered_words[n_remove:]
            if not kept:
                probs_list.append(0.5)
            else:
                probs_list.append(pred_prob(kept))
        # Area under the curve (higher = less confident after removing important words)
        return np.trapz(probs_list, dx=1.0 / n_steps)

    aopc = 1.0 - compute_auc(lambda x: x, descending=True)
    # Seed random baseline for reproducibility
    random.seed(SEED)
    aopc_random = 1.0 - compute_auc(lambda x: random.random(), descending=True)
    aopc_optimal = 1.0 - compute_auc(lambda x: x, descending=False)

    denom = aopc_optimal - aopc_random
    if abs(denom) < 1e-10:
        return 0.0
    return (aopc - aopc_random) / denom


def evaluate_model(ckpt_dir, samples):
    """Run full XAI evaluation on one model checkpoint."""
    print(f"\n  Loading {ckpt_dir.name}...")
    try:
        model, tokenizer, name = load_model_from_ckpt(ckpt_dir)
    except Exception as e:
        print(f"  [SKIP] Cannot load: {e}")
        return None

    parsed = parse_ckpt_name(name)
    # samples passed in from main() to avoid redundant dataset reloading
    texts, labels, sources = samples["texts"], samples["labels"], samples["source"]

    results = []
    for idx in range(len(texts)):
        text = texts[idx]
        label = labels[idx]
        source = sources[idx]

        # LIME (5 seeds for stability)
        lime_results = []
        for seed in SEED_VALUES[:N_STABILITY_SEEDS]:
            lime_results.append(compute_lime(model, tokenizer, text, label, seed))

        # SHAP
        shap_attr = compute_shap(model, tokenizer, texts, idx)

        # Integrated Gradients
        ig_attr = compute_integrated_gradients(model, tokenizer, text, label)

        # Attention
        attn_attr = compute_attention(model, tokenizer, text)

        # NAOPC for each method
        naopc_scores = {}
        for method_name, attr in [("lime", lime_results[0]), ("shap", shap_attr),
                                   ("ig", ig_attr), ("attention", attn_attr)]:
            if attr:
                naopc_scores[method_name] = compute_naopc(
                    model, tokenizer, text, label, attr
                )
            else:
                naopc_scores[method_name] = None

        # LIME stability (Spearman rank across seeds)
        lime_stability = 0.0
        if len(lime_results) >= 2:
            ranks = []
            for r in lime_results:
                ranks.append([w for w, _ in sorted(r.items(), key=lambda x: -abs(x[1]))])
            cors = []
            for i in range(len(ranks)):
                for j in range(i+1, len(ranks)):
                    common = set(ranks[i][:5]) | set(ranks[j][:5])
                    if len(common) >= 3:
                        r1 = [ranks[i].index(w) if w in ranks[i] else len(ranks[i]) for w in common]
                        r2 = [ranks[j].index(w) if w in ranks[j] else len(ranks[j]) for w in common]
                        cor, _ = spearmanr(r1, r2)
                        cors.append(cor if not np.isnan(cor) else 0)
            lime_stability = np.mean(cors) if cors else 0.0

        # Cross-method agreement (top-5 tokens overlap)
        method_tokens = {}
        for method_name, attr in [("lime", lime_results[0]), ("shap", shap_attr),
                                   ("ig", ig_attr), ("attention", attn_attr)]:
            if attr:
                method_tokens[method_name] = set(
                    [w for w, _ in sorted(attr.items(), key=lambda x: -abs(x[1]))[:5]]
                )

        agreement = 0.0
        pairs = 0
        method_names = list(method_tokens.keys())
        for i in range(len(method_names)):
            for j in range(i+1, len(method_names)):
                s1, s2 = method_tokens[method_names[i]], method_tokens[method_names[j]]
                if s1 and s2:
                    jaccard = len(s1 & s2) / len(s1 | s2)
                    agreement += jaccard
                    pairs += 1
        cross_agreement = agreement / pairs if pairs > 0 else 0.0

        results.append({
            "model": name, "variant": parsed["variant"],
            "temperature": parsed["temperature"], "lora_r": parsed["lora_r"],
            "seed": parsed["seed"],
            "text_idx": idx, "source": source,
            "label": "AI" if label == 1 else "Human",
            "lime_naopc": naopc_scores.get("lime"),
            "shap_naopc": naopc_scores.get("shap"),
            "ig_naopc": naopc_scores.get("ig"),
            "attn_naopc": naopc_scores.get("attention"),
            "lime_stability": lime_stability,
            "cross_method_agreement": cross_agreement,
        })

    del model; gc.collect(); torch.cuda.empty_cache()
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="XAI Evaluation")
    parser.add_argument("--ckpts", type=str, default=None,
        help="Comma-separated checkpoint dir names (default: auto-discover all)")
    args = parser.parse_args()

    print("=" * 70)
    print("  XAI Evaluation with NAOPC + IG + Cross-Method Consensus")
    print("  [Edin et al. 2025 NAOPC | Dehdarirad 2025 IG | Shukla 2025 consensus]")
    print("=" * 70)

    all_ckpts = get_checkpoint_dirs()
    if args.ckpts:
        names = [n.strip() for n in args.ckpts.split(",")]
        all_names = [c.name for c in all_ckpts]
        ckpts = [c for c in all_ckpts if c.name in names]
        missing = [n for n in names if n not in all_names]
        if missing:
            print(f"  [WARN] Checkpoints not found: {missing}")
    else:
        ckpts = all_ckpts
    print(f"  Evaluating {len(ckpts)} checkpoints")

    samples = get_sample_segments()
    print(f"  Loaded {len(samples['texts'])} test segments")

    all_results = []
    for ckpt in ckpts:
        state = SafeState(f"xai_{ckpt.name}")
        state.load()
        if state.is_done("completed"):
            print(f"  [SKIP] {ckpt.name} already evaluated")
            continue

        df = evaluate_model(ckpt, samples)
        if df is not None:
            all_results.append(df)
            df.to_csv(RESULTS_DIR / f"xai_{ckpt.name}.csv", index=False)
            state.mark_completed("completed")
            state.save()

    if all_results:
        full = pd.concat(all_results, ignore_index=True)
        full.to_csv(RESULTS_DIR / "xai_all_results_naopc.csv", index=False)
        print(f"\n  Summary:")
        for model_name in full["model"].unique():
            mdf = full[full["model"] == model_name]
            print(f"  {model_name}:")
            def _safe_mean(series):
                val = series.mean(skipna=True)
                return f"{val:.3f}" if pd.notna(val) else "N/A"
            print(f"    NAOPC LIME={_safe_mean(mdf['lime_naopc'])} "
                  f"SHAP={_safe_mean(mdf['shap_naopc'])} "
                  f"IG={_safe_mean(mdf['ig_naopc'])} "
                  f"Attn={_safe_mean(mdf['attn_naopc'])}")
            print(f"    LIME stability={_safe_mean(mdf['lime_stability'])} "
                  f"Cross-agreement={_safe_mean(mdf['cross_method_agreement'])}")

    print(f"\nDone! Results: {RESULTS_DIR / 'xai_all_results_naopc.csv'}")


if __name__ == "__main__":
    atomic_run(main, "run_xai_eval")
