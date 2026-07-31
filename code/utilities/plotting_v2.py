"""
Publication-Quality Figures for PFE Thesis (Chapter 4).

Reads CSV results from results/ and generates professional plots.
All figures use IEEE/Springer-compatible styling.

Usage:
    python plotting_v2.py              # Generate all plots
    python plotting_v2.py --dpi 600    # Higher resolution for print
"""
import sys, os, argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS_DIR, PRIMARY_MODELS, TEMP_KEYS, DISTORTION_TYPES

# ── Style ──────────────────────────────────────────────────────────────────────
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
plt.rcParams.update(STYLE)

PALETTE = {
    "arabert": "#2563EB",
    "camelbert-msa": "#DC2626",
    "camelbert-ca": "#059669",
    "camelbert-mix": "#7C3AED",
}
TEMP_COLORS = {"low": "#3B82F6", "medium": "#F59E0B", "high": "#EF4444"}
CONFIG_COLORS = {"default": "#6366F1", "lower_lr": "#22C55E", "strong_reg": "#F97316", "best_reg": "#EC4899"}

FIGURES_DIR = RESULTS_DIR.parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save(fig, name, dpi=300):
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {path}")


# ════════════════════════════════════════════════════════════════════════════════
# 1. TUNING: F1 Comparison Bar Chart
# ════════════════════════════════════════════════════════════════════════════════
def plot_tuning_f1(dpi):
    df = pd.read_csv(RESULTS_DIR / "tuning_results.csv") if (RESULTS_DIR / "tuning_results.csv").exists() else None
    if df is None:
        print("  [SKIP] tuning_results.csv not found")
        return

    fig, axes = plt.subplots(1, len(PRIMARY_MODELS), figsize=(7 * len(PRIMARY_MODELS), 5), sharey=True)
    if len(PRIMARY_MODELS) == 1:
        axes = [axes]

    for ax, model_key in zip(axes, PRIMARY_MODELS):
        sub = df[df["model"] == model_key]
        if sub.empty:
            continue
        configs = sub["config"].unique()
        temps = sub["dataset"].unique()
        x = np.arange(len(temps))
        w = 0.8 / len(configs)

        for i, cfg in enumerate(configs):
            cfg_data = sub[sub["config"] == cfg]
            vals = [cfg_data[cfg_data["dataset"] == t]["test_f1_ai"].values[0] * 100
                    if len(cfg_data[cfg_data["dataset"] == t]) > 0 else 0 for t in temps]
            color = CONFIG_COLORS.get(cfg, "#888888")
            bars = ax.bar(x + i * w - 0.4 + w/2, vals, w * 0.9, label=cfg, color=color, edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_xlabel("Temperature Dataset")
        ax.set_ylabel("F1 (AI Class) %")
        ax.set_title(f"{model_key.upper()}", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in temps])
        ax.set_ylim(0, 105)
        ax.legend(title="Config", loc="lower right", framealpha=0.9)

    fig.suptitle("Hyperparameter Tuning: F1 Score by Model × Temperature × Config", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, "fig1_tuning_f1_comparison", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 2. TUNING: Overfitting (Loss Gap) Chart
# ════════════════════════════════════════════════════════════════════════════════
def plot_loss_gap(dpi):
    df = pd.read_csv(RESULTS_DIR / "tuning_results.csv") if (RESULTS_DIR / "tuning_results.csv").exists() else None
    if df is None:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    sub = df[df["dataset"] == "medium"].copy()
    if sub.empty:
        sub = df.copy()
    sub["label"] = sub["model"] + " / " + sub["config"]
    sub = sub.sort_values("loss_gap", ascending=True)

    colors = [PALETTE.get(row["model"], "#888") for _, row in sub.iterrows()]
    bars = ax.barh(sub["label"], sub["loss_gap"], color=colors, edgecolor="white", height=0.6)

    for bar, val in zip(bars, sub["loss_gap"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)

    ax.set_xlabel("Loss Gap (Train Loss − Val Loss)")
    ax.set_title("Overfitting Reduction: Loss Gap by Configuration", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig2_loss_gap_overfitting", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 3. CROSS-TEMP: Generalization Heatmap
# ════════════════════════════════════════════════════════════════════════════════
def plot_cross_temp_heatmap(dpi):
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"cross_temp_results_{model}.csv"
        if not path.exists():
            print(f"  [SKIP] {path.name}")
            continue
        df = pd.read_csv(path)
        temps = ["low", "medium", "high"]
        matrix = np.zeros((3, 3))
        for _, row in df.iterrows():
            ti = temps.index(row["train_temp"]) if row["train_temp"] in temps else -1
            tj = temps.index(row["test_temp"]) if row["test_temp"] in temps else -1
            if ti >= 0 and tj >= 0:
                matrix[ti][tj] = row["test_f1_ai"] * 100

        fig, ax = plt.subplots(figsize=(6, 5))
        cmap = LinearSegmentedColormap.from_list("custom", ["#FEE2E2", "#FBBF24", "#22C55E", "#166534"])
        im = ax.imshow(matrix, cmap=cmap, vmin=50, vmax=100, aspect="auto")

        for i in range(3):
            for j in range(3):
                val = matrix[i][j]
                color = "white" if val > 85 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                        fontweight="bold", fontsize=14, color=color)

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        labels = ["T=0.1\n(Low)", "T=0.7\n(Medium)", "T=1.5\n(High)"]
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Test Temperature", fontweight="bold")
        ax.set_ylabel("Train Temperature", fontweight="bold")
        ax.set_title(f"Cross-Temperature Generalization — {model.upper()}\nF1 (AI Class) %", fontweight="bold")
        fig.colorbar(im, ax=ax, label="F1 (%)", shrink=0.8)
        fig.tight_layout()
        save(fig, f"fig3_cross_temp_heatmap_{model}", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 4. K-FOLD CV: Box Plot
# ════════════════════════════════════════════════════════════════════════════════
def plot_cv_boxplot(dpi):
    found = False
    for model in PRIMARY_MODELS:
        for ds in ["medium", "low", "high"]:
            path = RESULTS_DIR / f"cv_results_{model}_{ds}.csv"
            if not path.exists():
                continue
            found = True
            df = pd.read_csv(path)

            fig, ax = plt.subplots(figsize=(8, 5))
            metrics = ["accuracy", "f1_ai", "f1_human", "precision_ai", "recall_ai"]
            available = [m for m in metrics if m in df.columns]
            data = [df[m].values * 100 for m in available]

            bp = ax.boxplot(data, labels=[m.replace("_", "\n") for m in available],
                           patch_artist=True, widths=0.5,
                           boxprops=dict(facecolor="#DBEAFE", edgecolor="#2563EB", linewidth=1.5),
                           medianprops=dict(color="#DC2626", linewidth=2),
                           whiskerprops=dict(color="#2563EB"), capprops=dict(color="#2563EB"),
                           flierprops=dict(marker="o", markerfacecolor="#EF4444", markersize=6))

            for i, m in enumerate(available):
                vals = df[m].values * 100
                ax.text(i + 1, vals.mean() + 0.3, f"μ={vals.mean():.1f}±{vals.std():.1f}",
                        ha="center", fontsize=8, color="#1E40AF", fontweight="bold")

            ax.set_ylabel("Score (%)")
            ax.set_title(f"K=5 Cross-Validation — {model.upper()} (T={ds})", fontweight="bold")
            ax.set_ylim(max(0, data[0].min() - 5), 105)
            fig.tight_layout()
            save(fig, f"fig4_cv_boxplot_{model}_{ds}", dpi)

    if not found:
        print("  [SKIP] No CV results found")


# ════════════════════════════════════════════════════════════════════════════════
# 5. XAI TEMPERATURE: Faithfulness Comparison
# ════════════════════════════════════════════════════════════════════════════════
def plot_xai_temperature(dpi):
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"xai_temperature_results_{model}.csv"
        if not path.exists():
            print(f"  [SKIP] {path.name}")
            continue
        df = pd.read_csv(path)

        metrics = ["lime_faithfulness", "attention_faithfulness", "shap_faithfulness"]
        available = [m for m in metrics if m in df.columns]
        if not available:
            continue

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot 1: Faithfulness
        ax = axes[0]
        temps_present = [t for t in TEMP_KEYS if t in df["temperature"].values]
        x = np.arange(len(temps_present))
        method_names = {"lime_faithfulness": "LIME", "attention_faithfulness": "Attention", "shap_faithfulness": "SHAP"}
        method_colors = {"lime_faithfulness": "#22C55E", "attention_faithfulness": "#3B82F6", "shap_faithfulness": "#EF4444"}
        w = 0.25
        for i, m in enumerate(available):
            vals = [df[df["temperature"] == t][m].mean() for t in temps_present]
            ax.bar(x + i * w - w, vals, w * 0.9, label=method_names.get(m, m),
                   color=method_colors.get(m, "#888"), edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in temps_present])
        ax.set_ylabel("Faithfulness (%)")
        ax.set_title("Faithfulness by Temperature", fontweight="bold")
        ax.legend()

        # Plot 2: Sufficiency
        ax = axes[1]
        suff_metrics = ["lime_sufficiency", "attention_sufficiency", "shap_sufficiency"]
        suff_available = [m for m in suff_metrics if m in df.columns]
        method_colors_s = {"lime_sufficiency": "#22C55E", "attention_sufficiency": "#3B82F6", "shap_sufficiency": "#EF4444"}
        method_names_s = {"lime_sufficiency": "LIME", "attention_sufficiency": "Attention", "shap_sufficiency": "SHAP"}
        for i, m in enumerate(suff_available):
            vals = [df[df["temperature"] == t][m].mean() for t in temps_present]
            ax.bar(x + i * w - w, vals, w * 0.9, label=method_names_s.get(m, m),
                   color=method_colors_s.get(m, "#888"), edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in temps_present])
        ax.set_ylabel("Sufficiency (%)")
        ax.set_title("Sufficiency by Temperature", fontweight="bold")
        ax.legend()

        # Plot 3: Agreement
        ax = axes[2]
        agree_metrics = ["lime_attn_agreement", "shap_lime_agreement", "shap_attn_agreement"]
        agree_available = [m for m in agree_metrics if m in df.columns]
        agree_names = {"lime_attn_agreement": "LIME↔Attn", "shap_lime_agreement": "SHAP↔LIME", "shap_attn_agreement": "SHAP↔Attn"}
        agree_colors = {"lime_attn_agreement": "#8B5CF6", "shap_lime_agreement": "#F59E0B", "shap_attn_agreement": "#06B6D4"}
        for i, m in enumerate(agree_available):
            vals = [df[df["temperature"] == t][m].mean() for t in temps_present]
            ax.bar(x + i * w - w, vals, w * 0.9, label=agree_names.get(m, m),
                   color=agree_colors.get(m, "#888"), edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in temps_present])
        ax.set_ylabel("Jaccard Agreement (%)")
        ax.set_title("Method Agreement by Temperature", fontweight="bold")
        ax.legend()

        fig.suptitle(f"XAI Metrics Across Temperatures — {model.upper()}", fontweight="bold", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        save(fig, f"fig5_xai_temperature_{model}", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 6. AOPC Curve
# ════════════════════════════════════════════════════════════════════════════════
def plot_aopc(dpi):
    path = RESULTS_DIR / "xai_aopc_results.csv"
    if not path.exists():
        print("  [SKIP] xai_aopc_results.csv")
        return
    df = pd.read_csv(path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: AOPC distribution
    ax1.hist(df["aopc"], bins=15, color="#3B82F6", edgecolor="white", alpha=0.8)
    mean_val = df["aopc"].mean()
    ax1.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=2, label=f"Mean = {mean_val:.2f}%")
    ax1.set_xlabel("AOPC (%)")
    ax1.set_ylabel("Count")
    ax1.set_title("AOPC Distribution", fontweight="bold")
    ax1.legend()

    # Right: AOPC by distortion type
    if "distortion_type" in df.columns:
        grouped = df.groupby("distortion_type")["aopc"].agg(["mean", "std"]).sort_values("mean", ascending=True)
        colors = ["#22C55E" if v > 5 else "#EF4444" for v in grouped["mean"]]
        ax2.barh(grouped.index, grouped["mean"], xerr=grouped["std"], color=colors,
                 edgecolor="white", capsize=3)
        ax2.axvline(5, color="#F59E0B", linestyle="--", linewidth=1.5, label="Faithfulness threshold (5%)")
        ax2.set_xlabel("AOPC (%)")
        ax2.set_title("AOPC by Distortion Type", fontweight="bold")
        ax2.legend(loc="lower right")

    fig.suptitle("Area Over Perturbation Curve (AOPC) — Explanation Faithfulness", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "fig6_aopc", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 7. MULTI-SEED: Reproducibility
# ════════════════════════════════════════════════════════════════════════════════
def plot_multi_seed(dpi):
    found = False
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"multi_seed_results_{model}.csv"
        if not path.exists():
            continue
        found = True
        df = pd.read_csv(path)

        fig, ax = plt.subplots(figsize=(7, 5))
        seeds = df["seed"].values
        x = np.arange(len(seeds))

        acc = df["test_accuracy"].values * 100
        f1 = df["test_f1_ai"].values * 100

        ax.bar(x - 0.15, acc, 0.3, label="Accuracy", color="#3B82F6", edgecolor="white")
        ax.bar(x + 0.15, f1, 0.3, label="F1 (AI)", color="#EF4444", edgecolor="white")

        for i in range(len(seeds)):
            ax.text(x[i] - 0.15, acc[i] + 0.3, f"{acc[i]:.1f}", ha="center", fontsize=9, fontweight="bold")
            ax.text(x[i] + 0.15, f1[i] + 0.3, f"{f1[i]:.1f}", ha="center", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"Seed {s}" for s in seeds])
        ax.set_ylabel("Score (%)")
        ax.set_ylim(max(0, min(acc.min(), f1.min()) - 5), 105)
        ax.set_title(f"Reproducibility Across Seeds — {model.upper()}\n"
                     f"Accuracy: {acc.mean():.2f}±{acc.std():.2f}%  |  "
                     f"F1: {f1.mean():.2f}±{f1.std():.2f}%", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        save(fig, f"fig7_multi_seed_{model}", dpi)

    if not found:
        print("  [SKIP] No multi-seed results found")


# ════════════════════════════════════════════════════════════════════════════════
# 8. TRAINING CURVES (from tuning epochs_detail)
# ════════════════════════════════════════════════════════════════════════════════
def plot_training_curves(dpi):
    path = RESULTS_DIR / "tuning_results.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "epochs_detail" not in df.columns:
        return

    # Pick default config for each model on medium dataset
    for model in PRIMARY_MODELS:
        row = df[(df["model"] == model) & (df["dataset"] == "medium") & (df["config"] == "default")]
        if row.empty:
            row = df[(df["model"] == model)].head(1)
        if row.empty:
            continue

        try:
            epochs = json.loads(row.iloc[0]["epochs_detail"])
        except (json.JSONDecodeError, TypeError):
            continue
        if not epochs:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ep = [e["epoch"] for e in epochs]
        train_loss = [e.get("train_loss", 0) or 0 for e in epochs]
        val_loss = [e["val_loss"] for e in epochs]

        ax.plot(ep, train_loss, "o-", color="#3B82F6", linewidth=2, markersize=6, label="Train Loss")
        ax.plot(ep, val_loss, "s--", color="#EF4444", linewidth=2, markersize=6, label="Val Loss")

        # Shade the gap
        ax.fill_between(ep, train_loss, val_loss, alpha=0.1, color="#F59E0B", label="Loss Gap (Overfitting)")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training Curves — {model.upper()} (T=medium, default config)", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        save(fig, f"fig8_training_curves_{model}", dpi)

# ════════════════════════════════════════════════════════════════════════════════
# 9. CONFUSION MATRIX (from evaluate_best predictions)
# ════════════════════════════════════════════════════════════════════════════════
def plot_confusion_matrix(dpi):
    from sklearn.metrics import confusion_matrix

    for model in PRIMARY_MODELS:
        panels = []
        for temp in TEMP_KEYS:
            path = RESULTS_DIR / f"predictions_{model}_{temp}.csv"
            if path.exists():
                panels.append((temp, pd.read_csv(path)))

        if not panels:
            print(f"  [SKIP] No prediction CSVs for {model}")
            continue

        fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5))
        if len(panels) == 1:
            axes = [axes]

        for ax, (temp, df) in zip(axes, panels):
            cm = confusion_matrix(df["label_int"], df["predicted"])
            im = ax.imshow(cm, cmap="Blues", aspect="auto")
            for i in range(2):
                for j in range(2):
                    color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                            fontsize=18, fontweight="bold", color=color)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Human", "AI"])
            ax.set_yticklabels(["Human", "AI"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            acc = (df["predicted"] == df["label_int"]).mean() * 100
            ax.set_title(f"T={temp} (Acc={acc:.1f}%)", fontweight="bold")

        fig.suptitle(f"Confusion Matrix — {model.upper()}", fontweight="bold", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        save(fig, f"fig9_confusion_matrix_{model}", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 10. ROC CURVE (from evaluate_best predictions)
# ════════════════════════════════════════════════════════════════════════════════
def plot_roc_curve(dpi):
    from sklearn.metrics import roc_curve, auc

    for model in PRIMARY_MODELS:
        fig, ax = plt.subplots(figsize=(7, 6))
        found = False

        for temp in TEMP_KEYS:
            path = RESULTS_DIR / f"predictions_{model}_{temp}.csv"
            if not path.exists():
                continue
            found = True
            df = pd.read_csv(path)
            fpr, tpr, _ = roc_curve(df["label_int"], df["prob_ai"])
            roc_auc = auc(fpr, tpr)
            color = TEMP_COLORS.get(temp, "#888")
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"T={temp} (AUC={roc_auc:.3f})")

        if not found:
            plt.close(fig)
            print(f"  [SKIP] No prediction CSVs for {model}")
            continue

        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="Random (AUC=0.500)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {model.upper()}", fontweight="bold")
        ax.legend(loc="lower right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        fig.tight_layout()
        save(fig, f"fig10_roc_curve_{model}", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 11. PER-DISTORTION F1 (from evaluate_best)
# ════════════════════════════════════════════════════════════════════════════════
def plot_per_distortion_f1(dpi):
    for model in PRIMARY_MODELS:
        panels = []
        for temp in TEMP_KEYS:
            path = RESULTS_DIR / f"per_distortion_f1_{model}_{temp}.csv"
            if path.exists():
                df = pd.read_csv(path)
                if not df.empty:
                    panels.append((temp, df))

        if not panels:
            print(f"  [SKIP] No per-distortion CSVs for {model}")
            continue

        fig, ax = plt.subplots(figsize=(12, 6))
        all_distortions = sorted(set(d for _, df in panels for d in df["distortion"].values))
        x = np.arange(len(all_distortions))
        w = 0.8 / len(panels)

        for i, (temp, df) in enumerate(panels):
            vals = []
            for d in all_distortions:
                row = df[df["distortion"] == d]
                vals.append(row["f1_ai"].values[0] * 100 if len(row) > 0 else 0)
            color = TEMP_COLORS.get(temp, "#888")
            bars = ax.bar(x + i * w - 0.4 + w/2, vals, w * 0.9,
                         label=f"T={temp}", color=color, edgecolor="white")
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                            f"{v:.0f}", ha="center", fontsize=7, fontweight="bold")

        ax.set_xticks(x)
        short_names = [d.replace("_", "\n") for d in all_distortions]
        ax.set_xticklabels(short_names, fontsize=9)
        ax.set_ylabel("F1 (AI Class) %")
        ax.set_ylim(0, 110)
        ax.set_title(f"Detection F1 by Distortion Type — {model.upper()}", fontweight="bold")
        ax.legend(title="Temperature")
        fig.tight_layout()
        save(fig, f"fig11_per_distortion_f1_{model}", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# 12. ERROR ANALYSIS: FP/FN by Temperature
# ════════════════════════════════════════════════════════════════════════════════
def plot_error_analysis(dpi):
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"errors_by_temp_{model}.csv"
        if not path.exists():
            print(f"  [SKIP] errors_by_temp_{model}.csv")
            continue
        df = pd.read_csv(path)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Left: FP vs FN count by temperature
        summary = df.groupby(["temperature", "error_type"]).size().unstack(fill_value=0)
        temps = [t for t in TEMP_KEYS if t in summary.index]
        x = np.arange(len(temps))
        fp_vals = [summary.loc[t, "FP"] if "FP" in summary.columns and t in summary.index else 0 for t in temps]
        fn_vals = [summary.loc[t, "FN"] if "FN" in summary.columns and t in summary.index else 0 for t in temps]

        ax1.bar(x - 0.15, fp_vals, 0.3, label="False Positives", color="#EF4444", edgecolor="white")
        ax1.bar(x + 0.15, fn_vals, 0.3, label="False Negatives", color="#3B82F6", edgecolor="white")
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"T={t}" for t in temps])
        ax1.set_ylabel("Error Count")
        ax1.set_title("FP vs FN by Temperature", fontweight="bold")
        ax1.legend()

        # Right: Errors by distortion type
        if "distortion_type" in df.columns:
            dist_errs = df[df["error_type"] == "FN"].groupby("distortion_type").size().sort_values(ascending=True)
            colors = ["#F97316" if v > dist_errs.median() else "#22C55E" for v in dist_errs.values]
            ax2.barh(dist_errs.index, dist_errs.values, color=colors, edgecolor="white")
            ax2.set_xlabel("False Negative Count")
            ax2.set_title("Missed AI Segments by Distortion", fontweight="bold")

        fig.suptitle(f"Error Analysis — {model.upper()}", fontweight="bold", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        save(fig, f"fig12_error_analysis_{model}", dpi)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Generate thesis figures")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (300 for thesis, 600 for print)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Generating Thesis Figures")
    print("=" * 60)

    # From tuning_results.csv
    plot_tuning_f1(args.dpi)
    plot_loss_gap(args.dpi)
    plot_training_curves(args.dpi)

    # From cross_temp / cv / multi_seed results
    plot_cross_temp_heatmap(args.dpi)
    plot_cv_boxplot(args.dpi)
    plot_multi_seed(args.dpi)

    # From XAI results
    plot_xai_temperature(args.dpi)
    plot_aopc(args.dpi)

    # From evaluate_best.py predictions
    plot_confusion_matrix(args.dpi)
    plot_roc_curve(args.dpi)
    plot_per_distortion_f1(args.dpi)
    plot_error_analysis(args.dpi)

    print(f"\nAll figures saved to: {FIGURES_DIR}")
    print("Copy these into your thesis Chapter 4.")


if __name__ == "__main__":
    main()

