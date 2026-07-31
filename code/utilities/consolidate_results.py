"""
Consolidate all classification + XAI results into results_for_thesis/.
Produces a master table with 2 rows per model (classification + XAI),
plus per-chapter summary tables and LaTeX-friendly output.
"""
import sys, os, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TEMP_KEYS

GPU_DIR = Path(r"C:\Users\dell\Downloads\Telegram Desktop\ppfe_gpuoo\ppfe_gpu")
OUT_DIR = Path(r"C:\Users\dell\Desktop\ppfe\results_for_thesis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. CLASSIFICATION RESULTS ──────────────────────────────────────────────

def load_tuning():
    df = pd.read_csv("tuning_results.csv")
    df["group"] = "full_ft"
    df["arch"] = df["model"].apply(lambda x: "AraBERT" if x == "arabert" else "CamelBERT-MSA")
    df["temp"] = df["dataset"]
    df["variant"] = df["config"]
    df["rank"] = ""
    df["seed"] = ""
    df["f1_ai"] = df["test_f1_ai"]
    df["f1_human"] = df["test_f1_human"]
    df["accuracy"] = df["test_accuracy"]
    return df[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy","final_train_loss","final_val_loss","n_epochs"]]

def load_lora():
    df = pd.read_csv(GPU_DIR / "lora_tuning_results.csv")
    df["group"] = "lora"
    df["arch"] = "AraBERT"
    df["temp"] = df["dataset"]
    df["variant"] = "lora_r" + df["lora_r"].astype(str)
    df["rank"] = df["lora_r"].astype(str)
    df["seed"] = df["seed"].astype(str)
    df["f1_ai"] = df["test_f1_ai"]
    df["f1_human"] = df["test_f1_human"]
    df["accuracy"] = df["test_accuracy"]
    df["final_train_loss"] = ""
    df["final_val_loss"] = df["final_val_loss"]
    df["n_epochs"] = df["n_epochs"]
    return df[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy","final_train_loss","final_val_loss","n_epochs"]]

def load_smart():
    df = pd.read_csv(GPU_DIR / "lora_smart_results.csv")
    df["group"] = "smart"
    df["arch"] = "AraBERT"
    df["temp"] = df["dataset"]
    df["variant"] = "smart_r" + df["lora_r"].astype(str)
    df["rank"] = df["lora_r"].astype(str)
    df["seed"] = df["seed"].astype(str)
    df["f1_ai"] = df["test_f1_ai"]
    df["f1_human"] = df["test_f1_human"]
    df["accuracy"] = df["test_accuracy"]
    df["final_train_loss"] = ""
    df["final_val_loss"] = df["final_val_loss"]
    df["n_epochs"] = df["n_epochs"]
    return df[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy","final_train_loss","final_val_loss","n_epochs"]]

def load_mixed():
    df = pd.read_csv(GPU_DIR / "lora_mixed_results.csv")
    rows = []
    for _, r in df.iterrows():
        for t in ["low","medium","high"]:
            rows.append({
                "group": "mixed",
                "arch": "AraBERT",
                "temp": "mixed",
                "variant": "mixed_r" + str(r["lora_r"]),
                "rank": str(r["lora_r"]),
                "seed": str(r["seed"]),
                "f1_ai": r[f"test_f1_{t}"],
                "f1_human": "",
                "accuracy": r[f"test_acc_{t}"],
                "final_train_loss": "",
                "final_val_loss": "",
                "n_epochs": "",
            })
    return pd.DataFrame(rows)

def load_contrastive():
    df = pd.read_csv(GPU_DIR / "contrastive_results.csv")
    df["group"] = "contrastive"
    df["arch"] = "AraBERT"
    df["temp"] = "mixed"
    df["variant"] = "contrastive"
    df["rank"] = ""
    df["seed"] = df["seed"].astype(str)
    df["f1_ai"] = df["test_f1_ai"]
    df["f1_human"] = ""
    df["accuracy"] = df["test_accuracy"]
    df["final_train_loss"] = ""
    df["final_val_loss"] = ""
    df["n_epochs"] = df["n_epochs"]
    return df[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy","final_train_loss","final_val_loss","n_epochs"]]

def load_baselines():
    df = pd.read_csv("baseline_holdout_results.csv")
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "group": "baseline",
            "arch": r["model"],
            "temp": r["temperature"],
            "variant": r["model"].lower(),
            "rank": "",
            "seed": "",
            "f1_ai": r["f1_ai"],
            "f1_human": r["f1_human"],
            "accuracy": r["accuracy"],
            "final_train_loss": "",
            "final_val_loss": "",
            "n_epochs": "",
        })
    return pd.DataFrame(rows)

def load_multi_seed():
    df = pd.read_csv("multi_seed_results_arabert.csv")
    df["group"] = "full_ft"
    df["arch"] = "AraBERT"
    df["temp"] = df["dataset"]
    df["variant"] = "default"
    df["rank"] = ""
    df["seed"] = df["seed"].astype(str)
    df["f1_ai"] = df["test_f1_ai"]
    df["f1_human"] = ""
    df["accuracy"] = df["test_accuracy"]
    df["final_train_loss"] = df["train_loss"]
    df["final_val_loss"] = df["val_loss"]
    df["n_epochs"] = ""
    return df[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy","final_train_loss","final_val_loss","n_epochs"]]

def load_cross_temp():
    df = pd.read_csv("cross_temp_results_arabert.csv")
    df["group"] = "full_ft"
    df["arch"] = "AraBERT"
    df["temp"] = df["train_temp"] + "→" + df["test_temp"]
    df["variant"] = "default"
    df["rank"] = ""
    df["seed"] = ""
    df["f1_ai"] = df["test_f1_ai"]
    df["f1_human"] = df["test_f1_human"]
    df["accuracy"] = df["test_accuracy"]
    df["final_train_loss"] = ""
    df["final_val_loss"] = ""
    df["n_epochs"] = ""
    return df[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy","final_train_loss","final_val_loss","n_epochs"]]

# Assemble classification master
clf_parts = [load_tuning(), load_lora(), load_smart(), load_mixed(), load_contrastive(), load_baselines(), load_multi_seed(), load_cross_temp()]
clf_master = pd.concat(clf_parts, ignore_index=True)
clf_master.insert(0, "row_type", "classification")

# ── 2. XAI RESULTS ────────────────────────────────────────────────────────

def compute_median_naopc():
    """Compute median NAOPC per variant+temp+rank+seed from xai_all_results_naopc.csv"""
    df = pd.read_csv(GPU_DIR / "xai_all_results_naopc.csv")
    # Parse unique checkpoint names into components
    rows = []
    for _, grp in df.groupby(["variant","temperature","lora_r","seed"]):
        v, t, r, s = grp["variant"].iloc[0], grp["temperature"].iloc[0], grp["lora_r"].iloc[0], grp["seed"].iloc[0]
        rows.append({
            "group_full": v,
            "temp": t,
            "rank": str(r) if pd.notna(r) else "",
            "seed": str(s),
            "lime_naopc": grp["lime_naopc"].median(),
            "shap_naopc": grp["shap_naopc"].median(),
            "ig_naopc": grp["ig_naopc"].median(),
            "attn_naopc": grp["attn_naopc"].median(),
            "lime_stability": grp["lime_stability"].median(),
            "cross_agreement": grp["cross_method_agreement"].median(),
            "n_segments": len(grp),
        })
    naopc = pd.DataFrame(rows)
    naopc["group"] = naopc["group_full"].str.replace("_lora_.*", "", regex=True)
    return naopc

naopc = compute_median_naopc()

# XAI medians by variant group (from already-computed CSVs)
def load_xai_medians():
    df = pd.read_csv(GPU_DIR / "xai_medians_by_variant.csv")
    df["group"] = df["Variant"]
    df["row_type"] = "xai"
    df["lime_naopc"] = df["LIME median"]
    df["shap_naopc"] = df["SHAP median"]
    df["ig_naopc"] = df["IG median"]
    df["attn_naopc"] = df["Attention median"]
    df["lime_stability_median"] = ""
    df["cross_agreement_median"] = ""
    return df

xai_variant = load_xai_medians()

def load_xai_medians_temp():
    df = pd.read_csv(GPU_DIR / "xai_medians_by_variant_temp.csv")
    df.columns = ["group","temp","n","lime_naopc","shap_naopc","ig_naopc","attn_naopc"]
    df["row_type"] = "xai"
    df["lime_stability_median"] = ""
    df["cross_agreement_median"] = ""
    return df

xai_temp = load_xai_medians_temp()

# Baseline LIME summary (compute per model+temperature from xai_baselines_lime.csv)
def load_baseline_xai():
    df = pd.read_csv("xai_baselines_lime.csv")
    rows = []
    for (model, temp), grp in df.groupby(["model","temperature"]):
        rows.append({
            "group": "baseline",
            "arch": model,
            "temp": temp,
            "variant": model.lower(),
            "rank": "",
            "seed": "",
            "row_type": "xai",
            "lime_naopc": "",
            "shap_naopc": "",
            "ig_naopc": "",
            "attn_naopc": "",
            "lime_stability_median": grp.groupby("segment_idx")["weight"].apply(lambda x: x.abs().mean()).mean(),
            "cross_agreement_median": "",
            "top_word": grp.groupby("word")["weight"].agg(lambda x: x.abs().mean()).idxmax(),
            "top_weight": grp.groupby("word")["weight"].agg(lambda x: x.abs().mean()).max(),
            "n_lime_segments": grp["segment_idx"].nunique(),
        })
    return pd.DataFrame(rows)

baseline_xai = load_baseline_xai()

# ── 3. MASTER TABLE (2 ROWS PER MODEL) ────────────────────────────────────

# For the 2-row-per-model format, each model variant is identified by:
# group + arch + temp + variant + rank + seed (when applicable)
# Row 1: classification metrics
# Row 2: XAI metrics

# Build the XAI side: per-model-variant median NAOPC
xai_master_rows = []

# LoRA: from naopc CSV where group=lora
for _, r in naopc[naopc["group"]=="lora"].iterrows():
    xai_master_rows.append({
        "group": "lora", "arch": "AraBERT", "temp": r["temp"],
        "variant": f"lora_r{r['rank']}", "rank": r["rank"], "seed": r["seed"],
        "lime_naopc": r["lime_naopc"], "shap_naopc": r["shap_naopc"],
        "ig_naopc": r["ig_naopc"], "attn_naopc": r["attn_naopc"],
        "lime_stability": r["lime_stability"], "cross_agreement": r["cross_agreement"],
    })

# SMART
for _, r in naopc[naopc["group"]=="smart"].iterrows():
    xai_master_rows.append({
        "group": "smart", "arch": "AraBERT", "temp": r["temp"],
        "variant": f"smart_r{r['rank']}", "rank": r["rank"], "seed": r["seed"],
        "lime_naopc": r["lime_naopc"], "shap_naopc": r["shap_naopc"],
        "ig_naopc": r["ig_naopc"], "attn_naopc": r["attn_naopc"],
        "lime_stability": r["lime_stability"], "cross_agreement": r["cross_agreement"],
    })

# Mixed
for _, r in naopc[naopc["group"]=="mixed"].iterrows():
    xai_master_rows.append({
        "group": "mixed", "arch": "AraBERT", "temp": r["temp"],
        "variant": f"mixed_r{r['rank']}", "rank": r["rank"], "seed": r["seed"],
        "lime_naopc": r["lime_naopc"], "shap_naopc": r["shap_naopc"],
        "ig_naopc": r["ig_naopc"], "attn_naopc": r["attn_naopc"],
        "lime_stability": r["lime_stability"], "cross_agreement": r["cross_agreement"],
    })

# Baselines (from baseline_xai)
for _, r in baseline_xai.iterrows():
    xai_master_rows.append({
        "group": "baseline", "arch": r["arch"], "temp": r["temp"],
        "variant": r["variant"], "rank": "", "seed": "",
        "lime_naopc": "", "shap_naopc": "", "ig_naopc": "", "attn_naopc": "",
        "lime_stability": r["lime_stability_median"], "cross_agreement": "",
    })

xai_master = pd.DataFrame(xai_master_rows)
xai_master.insert(0, "row_type", "xai")

# Also add variant-group-level XAI summary
xai_group_summary = pd.read_csv(GPU_DIR / "xai_medians_by_variant.csv")
xai_group_summary = xai_group_summary.rename(columns={
    "Variant": "variant_group",
    "LIME median": "lime_naopc",
    "SHAP median": "shap_naopc",
    "IG median": "ig_naopc",
    "Attention median": "attn_naopc",
})
stability = pd.read_csv(GPU_DIR / "xai_lime_stability.csv")[["Variant","Median"]].rename(columns={"Variant":"variant_group","Median":"lime_stability"})
agreement = pd.read_csv(GPU_DIR / "xai_cross_agreement.csv")[["Variant","Median"]].rename(columns={"Variant":"variant_group","Median":"cross_agreement"})
xai_group_summary = xai_group_summary.merge(stability, on="variant_group").merge(agreement, on="variant_group")

# ── 4. MASTER TABLE: CLASSIFICATION + XAI ROWS ────────────────────────────

# Classification rows
clf_subset = clf_master[["group","arch","temp","variant","rank","seed","f1_ai","f1_human","accuracy"]].copy()

# XAI rows
xai_subset = xai_master[["group","arch","temp","variant","rank","seed","lime_naopc","shap_naopc","ig_naopc","attn_naopc","lime_stability","cross_agreement"]].copy()

master = pd.merge(clf_subset, xai_subset, on=["group","arch","temp","variant","rank","seed"], how="outer", suffixes=("_clf","_xai"))

# Stack into 2 rows per model
clf_long = clf_subset.copy()
clf_long["metric_type"] = "Classification"
clf_long["f1_ai"] = clf_long["f1_ai"]
clf_long["accuracy"] = clf_long["accuracy"]
clf_long["f1_human"] = clf_long["f1_human"]
clf_long["lime_naopc"] = ""
clf_long["shap_naopc"] = ""
clf_long["ig_naopc"] = ""
clf_long["attn_naopc"] = ""
clf_long["lime_stability"] = ""
clf_long["cross_agreement"] = ""

xai_long = xai_subset.copy()
xai_long["metric_type"] = "Explanation (XAI)"
xai_long["f1_ai"] = ""
xai_long["accuracy"] = ""
xai_long["f1_human"] = ""

all_cols = ["group","arch","temp","variant","rank","seed","metric_type","f1_ai","f1_human","accuracy",
            "lime_naopc","shap_naopc","ig_naopc","attn_naopc","lime_stability","cross_agreement"]
master_long = pd.concat([clf_long[all_cols], xai_long[all_cols]], ignore_index=True)
master_long = master_long.sort_values(["group","arch","temp","variant","rank","seed","metric_type"]).reset_index(drop=True)

# ── 5. SAVE ────────────────────────────────────────────────────────────────

master_long.to_csv(OUT_DIR / "master_results.csv", index=False, encoding="utf-8-sig")
clf_master.to_csv(OUT_DIR / "classification_all.csv", index=False, encoding="utf-8-sig")
xai_master.to_csv(OUT_DIR / "xai_per_variant.csv", index=False, encoding="utf-8-sig")
xai_group_summary.to_csv(OUT_DIR / "xai_group_summary.csv", index=False, encoding="utf-8-sig")
baseline_xai.to_csv(OUT_DIR / "xai_baselines_summary.csv", index=False, encoding="utf-8-sig")
xai_temp.to_csv(OUT_DIR / "xai_by_temperature.csv", index=False, encoding="utf-8-sig")

# Cross-temp classification
cross_temp = load_cross_temp()
cross_temp.to_csv(OUT_DIR / "classification_cross_temp.csv", index=False, encoding="utf-8-sig")

print(f"All results saved to: {OUT_DIR}")
print(f"  master_results.csv: {len(master_long)} rows ({len(master_long)//2} models × 2 rows)")
print(f"  classification_all.csv: {len(clf_master)} rows")
print(f"  xai_per_variant.csv: {len(xai_master)} rows")
print(f"  xai_group_summary.csv: {len(xai_group_summary)} rows")
print(f"  xai_baselines_summary.csv: {len(baseline_xai)} rows")
print(f"  xai_by_temperature.csv: {len(xai_temp)} rows")
print(f"  classification_cross_temp.csv: {len(cross_temp)} rows")

# Quick summary for thesis
print("\n" + "="*70)
print("  THESIS SUMMARY: KEY NUMBERS")
print("="*70)
print(f"\n  Full-FT AraBERT (medium/default): F1={clf_master[(clf_master.group=='full_ft')&(clf_master.arch=='AraBERT')&(clf_master.temp=='medium')&(clf_master.variant=='default')]['f1_ai'].values[0]:.4f}")
print(f"  Full-FT CamelBERT-MSA (medium/default): F1={clf_master[(clf_master.group=='full_ft')&(clf_master.arch=='CamelBERT-MSA')&(clf_master.temp=='medium')&(clf_master.variant=='default')]['f1_ai'].values[0]:.4f}")
smart_med = xai_group_summary[xai_group_summary["variant_group"]=="smart"]
lora_med = xai_group_summary[xai_group_summary["variant_group"]=="lora"]
mixed_med = xai_group_summary[xai_group_summary["variant_group"]=="mixed"]
print(f"\n  SMART LoRA median NAOPC: LIME={smart_med['lime_naopc'].values[0]:.4f}, SHAP={smart_med['shap_naopc'].values[0]:.4f}, IG={smart_med['ig_naopc'].values[0]:.4f}, Attn={smart_med['attn_naopc'].values[0]:.4f}")
print(f"  Standard LoRA median NAOPC: LIME={lora_med['lime_naopc'].values[0]:.4f}, SHAP={lora_med['shap_naopc'].values[0]:.4f}, IG={lora_med['ig_naopc'].values[0]:.4f}, Attn={lora_med['attn_naopc'].values[0]:.4f}")
print(f"  Mixed LoRA median NAOPC:   LIME={mixed_med['lime_naopc'].values[0]:.4f}, SHAP={mixed_med['shap_naopc'].values[0]:.4f}, IG={mixed_med['ig_naopc'].values[0]:.4f}, Attn={mixed_med['attn_naopc'].values[0]:.4f}")
print(f"  LIME stability: SMART={smart_med['lime_stability'].values[0]:.4f}, LoRA={lora_med['lime_stability'].values[0]:.4f}, Mixed={mixed_med['lime_stability'].values[0]:.4f}")
print(f"  Cross-method agreement: SMART={smart_med['cross_agreement'].values[0]:.4f}, LoRA={lora_med['cross_agreement'].values[0]:.4f}, Mixed={mixed_med['cross_agreement'].values[0]:.4f}")
