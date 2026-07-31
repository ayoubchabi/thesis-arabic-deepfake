"""
Merge all 45 checkpoint XAI CSVs and re-run analysis.
Writes consistent outputs to both code/lora/ and results/08_xai_lora_naopc/.
"""
import glob
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_PLOT = True
except ImportError:
    HAVE_PLOT = False

CODE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path("c:/Users/dell/Desktop/ppfe_experiments_bundle/results/08_xai_lora_naopc")

METHOD_COLS = ["lime_naopc", "shap_naopc", "ig_naopc", "attn_naopc"]
QUALITY_COLS = ["lime_stability", "cross_method_agreement"]
CONFIG_COLS = ["variant", "temperature", "lora_r", "seed"]
OUTLIER_THRESHOLD = 50.0

def main():
    print("Finding all checkpoint CSVs...")
    files = sorted(glob.glob(str(RESULTS_DIR / "xai_ckpt_*.csv")))
    print(f"Found {len(files)} checkpoint CSVs.")
    
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        # Standardize naming just in case
        parsed_name = Path(f).stem.replace("xai_ckpt_", "")
        df["model"] = parsed_name
        dfs.append(df)
        
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Merged dataframe has {len(full_df):,} rows and {len(full_df.columns)} columns.")
    
    # Save merged files
    for dest_dir in [CODE_DIR, RESULTS_DIR]:
        full_df.to_csv(dest_dir / "xai_all_results_naopc.csv", index=False)
        print(f"Saved merged CSV to {dest_dir / 'xai_all_results_naopc.csv'}")

    # 1. Outliers
    mask = (full_df[METHOD_COLS].abs() > OUTLIER_THRESHOLD).any(axis=1)
    outliers = full_df[mask]
    print(f"Found {len(outliers):,} rows with extreme NAOPC values.")
    for dest_dir in [CODE_DIR, RESULTS_DIR]:
        outliers.to_csv(dest_dir / "outliers.csv", index=False)

    # 2. Per-method summary
    rows = []
    for col in METHOD_COLS:
        series = full_df[col].dropna()
        clean = series[series.abs() <= OUTLIER_THRESHOLD]
        rows.append({
            "method": col.replace("_naopc", ""),
            "n": len(series),
            "median": series.median(),
            "mean_raw": series.mean(),
            "mean_no_outliers": clean.mean(),
            "std_no_outliers": clean.std(),
            "n_outliers": len(series) - len(clean)
        })
    by_method = pd.DataFrame(rows).sort_values("median", ascending=False)
    print("\n=== Faithfulness by method (sorted by median) ===")
    print(by_method.to_string(index=False))
    for dest_dir in [CODE_DIR, RESULTS_DIR]:
        by_method.to_csv(dest_dir / "summary_by_method.csv", index=False)

    # 3. Per-configuration summary
    by_config = full_df.groupby(CONFIG_COLS)[METHOD_COLS].median().reset_index()
    print(f"\nWrote per-configuration medians ({len(by_config)} configs)")
    for dest_dir in [CODE_DIR, RESULTS_DIR]:
        by_config.to_csv(dest_dir / "summary_by_config.csv", index=False)

    # 4. AI vs Human
    by_label = full_df.groupby("label")[METHOD_COLS + QUALITY_COLS].median().reset_index()
    print("\n=== AI vs Human (median per method) ===")
    print(by_label.to_string(index=False))
    for dest_dir in [CODE_DIR, RESULTS_DIR]:
        by_label.to_csv(dest_dir / "summary_by_label.csv", index=False)

    # 5. Reliability
    print("\n=== Reliability metrics (overall median) ===")
    for col in QUALITY_COLS:
        print(f"  {col}: {full_df[col].median():.3f}")

    # 6. Plotting
    if HAVE_PLOT:
        clipped = full_df[METHOD_COLS].clip(-15, 15)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(
            [clipped[c].dropna() for c in METHOD_COLS],
            labels=[c.replace("_naopc", "") for c in METHOD_COLS],
            showmeans=True
        )
        ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.set_title("XAI method faithfulness (NAOPC, clipped to +/-15)")
        ax.set_ylabel("NAOPC score")
        fig.tight_layout()
        for dest_dir in [CODE_DIR, RESULTS_DIR]:
            fig.savefig(dest_dir / "method_comparison.png", dpi=120)
        print("Saved plots.")

if __name__ == "__main__":
    main()
