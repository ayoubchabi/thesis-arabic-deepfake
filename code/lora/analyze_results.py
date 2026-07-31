"""
Analyze XAI NAOPC results (xai_all_results_naopc.csv).

This script summarizes the faithfulness of four explanation methods
(LIME, SHAP, Integrated Gradients, Attention) for an AraBERT + LoRA
AI-vs-Human Arabic text classifier.

It is robust to the extreme outliers present in the raw NAOPC columns
(e.g. values in the thousands) by reporting medians and by flagging
outliers explicitly.

Usage:
    pip install pandas matplotlib
    python analyze_results.py

Outputs (written next to this script):
    summary_by_method.csv          Overall stats per XAI method
    summary_by_config.csv          Median faithfulness per configuration
    summary_by_label.csv           AI vs Human comparison per method
    outliers.csv                   Rows containing extreme NAOPC values
    method_comparison.png          Boxplot of method faithfulness (clipped)
"""

from pathlib import Path

import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")  # no display needed; save figures to file
    import matplotlib.pyplot as plt

    HAVE_PLOT = True
except ImportError:  # plotting is optional
    HAVE_PLOT = False

# --- Configuration ----------------------------------------------------------

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "xai_all_results_naopc.csv"

# The four explanation-method faithfulness columns.
METHOD_COLS = ["lime_naopc", "shap_naopc", "ig_naopc", "attn_naopc"]

# Quality / reliability columns.
QUALITY_COLS = ["lime_stability", "cross_method_agreement"]

# Columns that describe the experimental setup (used for grouping).
CONFIG_COLS = ["variant", "temperature", "lora_r", "seed"]

# Any NAOPC magnitude above this is treated as an extreme outlier.
# Normal values sit roughly within +/- 15; thousands are clearly errors.
OUTLIER_THRESHOLD = 50.0


# --- Helpers ----------------------------------------------------------------


def load_data(path: Path) -> pd.DataFrame:
    """Load the CSV and report basic shape information."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path.name}. "
            "Run this script from the same folder as the CSV."
        )
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns from {path.name}\n")
    return df


def find_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows where any NAOPC column exceeds the outlier threshold."""
    mask = (df[METHOD_COLS].abs() > OUTLIER_THRESHOLD).any(axis=1)
    return df[mask]


def summary_by_method(df: pd.DataFrame) -> pd.DataFrame:
    """Overall faithfulness statistics per XAI method.

    Median is the headline metric because the mean is destroyed by outliers.
    """
    rows = []
    for col in METHOD_COLS:
        series = df[col].dropna()
        clean = series[series.abs() <= OUTLIER_THRESHOLD]
        rows.append(
            {
                "method": col.replace("_naopc", ""),
                "n": len(series),
                "median": series.median(),
                "mean_raw": series.mean(),
                "mean_no_outliers": clean.mean(),
                "std_no_outliers": clean.std(),
                "n_outliers": len(series) - len(clean),
            }
        )
    return pd.DataFrame(rows).sort_values("median", ascending=False)


def summary_by_config(df: pd.DataFrame) -> pd.DataFrame:
    """Median faithfulness for each method, grouped by experimental setup."""
    grouped = df.groupby(CONFIG_COLS)[METHOD_COLS].median().reset_index()
    return grouped


def summary_by_label(df: pd.DataFrame) -> pd.DataFrame:
    """Compare faithfulness for AI-generated vs Human-written text."""
    grouped = df.groupby("label")[METHOD_COLS + QUALITY_COLS].median()
    return grouped.reset_index()


def plot_method_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Boxplot of method faithfulness, clipped to a readable range."""
    if not HAVE_PLOT:
        print("matplotlib not installed; skipping chart.")
        return
    clipped = df[METHOD_COLS].clip(-15, 15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(
        [clipped[c].dropna() for c in METHOD_COLS],
        labels=[c.replace("_naopc", "") for c in METHOD_COLS],
        showmeans=True,
    )
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_title("XAI method faithfulness (NAOPC, clipped to +/-15)")
    ax.set_ylabel("NAOPC score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved chart -> {out_path.name}")


# --- Main -------------------------------------------------------------------


def main() -> None:
    df = load_data(CSV_PATH)

    # 1. Outliers --------------------------------------------------------
    outliers = find_outliers(df)
    print(f"Found {len(outliers):,} rows with extreme NAOPC values "
          f"(|value| > {OUTLIER_THRESHOLD}).")
    outliers.to_csv(HERE / "outliers.csv", index=False)

    # 2. Per-method summary ---------------------------------------------
    by_method = summary_by_method(df)
    print("\n=== Faithfulness by method (sorted by median) ===")
    print(by_method.to_string(index=False))
    by_method.to_csv(HERE / "summary_by_method.csv", index=False)

    # 3. Per-configuration summary --------------------------------------
    by_config = summary_by_config(df)
    by_config.to_csv(HERE / "summary_by_config.csv", index=False)
    print(f"\nWrote per-configuration medians ({len(by_config)} configs) "
          "-> summary_by_config.csv")

    # 4. AI vs Human ----------------------------------------------------
    by_label = summary_by_label(df)
    print("\n=== AI vs Human (median per method) ===")
    print(by_label.to_string(index=False))
    by_label.to_csv(HERE / "summary_by_label.csv", index=False)

    # 5. Reliability ----------------------------------------------------
    print("\n=== Reliability metrics (overall median) ===")
    for col in QUALITY_COLS:
        print(f"  {col}: {df[col].median():.3f}")

    # 6. Chart ----------------------------------------------------------
    plot_method_comparison(df, HERE / "method_comparison.png")

    print("\nDone. Summary CSVs and the chart are in this folder.")


if __name__ == "__main__":
    main()
