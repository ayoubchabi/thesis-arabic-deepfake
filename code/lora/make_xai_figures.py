"""
make_xai_figures.py — Generate paper-quality XAI figures from NAOPC + F1 results.

Reads:
  - xai_all_results_naopc.csv        (XAI evaluation output)
  - lora_tuning_results.csv          (Standard LoRA F1 scores)
  - lora_smart_results.csv           (SMART LoRA F1 scores)
  - lora_mixed_results.csv           (Mixed-temp LoRA F1 scores)
  - contrastive_results.csv          (Contrastive F1 scores)

Writes PNGs to ./figures/

Run:  python make_xai_figures.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

CSV_XAI = ROOT / "xai_all_results_naopc.csv"
CSV_STD = ROOT / "lora_tuning_results.csv"
CSV_SMART = ROOT / "lora_smart_results.csv"
CSV_MIXED = ROOT / "lora_mixed_results.csv"
CSV_CONTRASTIVE = ROOT / "contrastive_results.csv"

VARIANTS = ["lora", "smart", "mixed", "contrastive"]
VARIANT_LABELS = {"lora": "Standard LoRA", "smart": "SMART LoRA", "mixed": "Mixed-temp", "contrastive": "Contrastive"}
VARIANT_COLORS = {"lora": "#4C78A8", "smart": "#F58518", "mixed": "#54A24B", "contrastive": "#B279A2"}
METHODS = ["lime", "shap", "ig", "attention"]
METHOD_LABELS = {"lime": "LIME", "shap": "SHAP", "ig": "Integrated Gradients", "attention": "Attention"}
METHOD_COLORS = {"lime": "#E45756", "shap": "#4C78A8", "ig": "#54A24B", "attention": "#F58518"}
NAOPC_COLS = [f"{m}_naopc" for m in METHODS]

rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})


def load_classification_f1() -> pd.DataFrame:
    """Load all classification CSVs and return DataFrame with (model, test_f1_ai)."""
    rows = []

    def _build_model(prefix, dataset, cfg, seed):
        if prefix == "contrastive":
            return f"ckpt_contrastive_arabert_seed{seed}"
        if prefix == "mixed":
            return f"ckpt_mixed_arabert_{cfg}_seed{seed}"
        return f"ckpt_{prefix}_arabert_{dataset}_{cfg}_seed{seed}"

    if CSV_STD.exists():
        df = pd.read_csv(CSV_STD)
        for _, r in df.iterrows():
            rows.append({"model": _build_model("lora", r["dataset"], r["config"], r["seed"]), "test_f1_ai": r["test_f1_ai"]})

    if CSV_SMART.exists():
        df = pd.read_csv(CSV_SMART)
        for _, r in df.iterrows():
            cfg = r["config"].replace("smart_", "")
            rows.append({"model": _build_model("smart_lora", r["dataset"], cfg, r["seed"]), "test_f1_ai": r["test_f1_ai"]})

    if CSV_MIXED.exists():
        df = pd.read_csv(CSV_MIXED)
        for _, r in df.iterrows():
            avg_f1 = np.mean([r["test_f1_low"], r["test_f1_medium"], r["test_f1_high"]])
            rows.append({"model": _build_model("mixed", "", r["config"], r["seed"]), "test_f1_ai": avg_f1})

    if CSV_CONTRASTIVE.exists():
        df = pd.read_csv(CSV_CONTRASTIVE)
        for _, r in df.iterrows():
            rows.append({"model": _build_model("contrastive", "", "", r["seed"]), "test_f1_ai": r["test_f1_ai"]})

    return pd.DataFrame(rows)


def load_xai() -> pd.DataFrame:
    """Load XAI results, compute mean NAOPC per model."""
    xai = pd.read_csv(CSV_XAI)
    naopc_cols = [c for c in NAOPC_COLS if c in xai.columns]
    xai["naopc_mean"] = xai[naopc_cols].mean(axis=1, skipna=True)
    return xai


def fig_xai1_method_comparison(xai):
    """Grouped bar: NAOPC per XAI method, grouped by variant."""
    means = xai.groupby("variant")[NAOPC_COLS].mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(VARIANTS))
    w = 0.9 / len(METHODS)
    for i, method in enumerate(METHODS):
        vals = means[method + "_naopc"].reindex(VARIANTS).values
        offset = (i - len(METHODS) / 2 + 0.5) * w
        ax.bar(x + offset, vals, w, label=METHOD_LABELS[method], color=METHOD_COLORS[method])
    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANTS])
    ax.set_ylabel("Mean NAOPC")
    ax.set_ylim(0, 0.5)
    ax.set_title("Faithfulness (NAOPC) by XAI method across training variants")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai1_method_comparison.png")
    plt.close(fig)


def fig_xai2_variant_comparison(xai):
    """Bar: mean NAOPC per variant (averaged across all methods)."""
    means = xai.groupby("variant")["naopc_mean"].mean().reindex(VARIANTS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [VARIANT_COLORS[v] for v in VARIANTS]
    bars = ax.bar(range(len(VARIANTS)), means.values, color=colors)
    for bar, v in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(len(VARIANTS)))
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANTS])
    ax.set_ylabel("Mean NAOPC (all methods)")
    ax.set_ylim(0, 0.4)
    ax.set_title("Overall explanation faithfulness by training variant")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai2_variant_comparison.png")
    plt.close(fig)


def fig_xai3_temperature_effect(xai):
    """Grouped bar: NAOPC by test temperature source."""
    temp_order = ["low", "medium", "high", "mixed"]
    temp_labels = {"low": "Low temp", "medium": "Medium temp", "high": "High temp", "mixed": "All temps"}
    present = [t for t in temp_order if t in xai["source"].unique() or t in xai["temperature"].unique()]
    means = xai.groupby("source")["naopc_mean"].mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(present))
    vals = [means.get(t, 0) for t in present]
    colors = ["#72B7B2", "#EEC643", "#E66C37", "#7A7A7A"]
    bars = ax.bar(x, vals, color=colors[:len(present)])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([temp_labels.get(t, t) for t in present])
    ax.set_ylabel("Mean NAOPC (all methods)")
    ax.set_ylim(0, 0.4)
    ax.set_title("Faithfulness by test temperature")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai3_temperature_effect.png")
    plt.close(fig)


def fig_xai4_lime_stability(xai):
    """Bar: LIME stability per variant."""
    means = xai.groupby("variant")["lime_stability"].mean().reindex(VARIANTS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [VARIANT_COLORS[v] for v in VARIANTS]
    bars = ax.bar(range(len(VARIANTS)), means.values, color=colors)
    for bar, v in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(len(VARIANTS)))
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANTS])
    ax.set_ylabel("LIME stability (Spearman ρ)")
    ax.set_ylim(0, 0.5)
    ax.set_title("LIME explanation stability across random seeds")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai4_lime_stability.png")
    plt.close(fig)


def fig_xai5_cross_agreement(xai):
    """Bar: cross-method agreement per variant."""
    means = xai.groupby("variant")["cross_method_agreement"].mean().reindex(VARIANTS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [VARIANT_COLORS[v] for v in VARIANTS]
    bars = ax.bar(range(len(VARIANTS)), means.values, color=colors)
    for bar, v in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(len(VARIANTS)))
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANTS])
    ax.set_ylabel("Jaccard index (top-5 tokens)")
    ax.set_ylim(0, 0.5)
    ax.set_title("Cross-method explanation agreement")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai5_cross_agreement.png")
    plt.close(fig)


def fig_xai6_naopc_vs_f1(xai, f1_df):
    """Scatter: NAOPC vs. classification F1, one point per checkpoint."""
    xai_mean = xai.groupby("model").agg(
        naopc_mean=("naopc_mean", "mean"),
        variant=("variant", "first"),
    ).reset_index()
    merged = xai_mean.merge(f1_df, on="model", how="inner")
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    for variant in VARIANTS:
        sub = merged[merged["variant"] == variant]
        if sub.empty:
            continue
        ax.scatter(sub["naopc_mean"], sub["test_f1_ai"], s=80,
                   c=VARIANT_COLORS[variant], label=VARIANT_LABELS[variant],
                   alpha=0.8, edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Mean NAOPC (faithfulness)")
    ax.set_ylabel(r"Test $F1_{AI}$ (performance)")
    ax.set_title("Faithfulness vs. performance (one point per checkpoint)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai6_naopc_vs_f1.png")
    plt.close(fig)


def fig_xai7_heatmap(xai):
    """Heatmap: variant × XAI method, cell = mean NAOPC."""
    means = xai.groupby("variant")[NAOPC_COLS].mean().reindex(VARIANTS)
    data = means.values
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(0.3, data.max()))
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
    ax.set_yticks(range(len(VARIANTS)))
    ax.set_yticklabels([VARIANT_LABELS[v] for v in VARIANTS])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > data.max() * 0.6 else "black", fontsize=10)
    plt.colorbar(im, ax=ax, label="Mean NAOPC")
    ax.set_title("NAOPC heatmap: training variant × XAI method")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_xai7_heatmap.png")
    plt.close(fig)


def main():
    if not CSV_XAI.exists():
        print(f"[ERROR] XAI results not found: {CSV_XAI}")
        print("  Run 'python run_xai_eval.py' first.")
        return

    xai = load_xai()
    f1_df = load_classification_f1()
    print(f"Loaded XAI: {len(xai)} rows from {len(xai['model'].unique())} checkpoints")
    print(f"Loaded F1:  {len(f1_df)} rows")

    fig_xai1_method_comparison(xai)
    print("  -> fig_xai1_method_comparison.png")

    fig_xai2_variant_comparison(xai)
    print("  -> fig_xai2_variant_comparison.png")

    fig_xai3_temperature_effect(xai)
    print("  -> fig_xai3_temperature_effect.png")

    fig_xai4_lime_stability(xai)
    print("  -> fig_xai4_lime_stability.png")

    fig_xai5_cross_agreement(xai)
    print("  -> fig_xai5_cross_agreement.png")

    fig_xai6_naopc_vs_f1(xai, f1_df)
    print("  -> fig_xai6_naopc_vs_f1.png")

    fig_xai7_heatmap(xai)
    print("  -> fig_xai7_heatmap.png")

    print(f"\nAll XAI figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
