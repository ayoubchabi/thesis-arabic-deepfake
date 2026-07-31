"""
Generate comparison tables and exports from all experiment results.

Usage:
    python report_results.py
"""
import sys, os
from pathlib import Path
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS_DIR, PRIMARY_MODELS


def load_csv(name):
    path = RESULTS_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return None


def report_tuning():
    df = load_csv("tuning_results.csv")
    if df is None:
        print("[SKIP] tuning_results.csv not found")
        return
    print("\n" + "=" * 85)
    print("  TUNING RESULTS — All runs")
    print("=" * 85)
    cols = ["model", "dataset", "config", "test_accuracy", "test_f1_ai",
            "final_train_loss", "final_val_loss", "loss_gap", "best_val_f1"]
    df_out = df[[c for c in cols if c in df.columns]]
    # Format percentages
    for c in ["test_accuracy", "test_f1_ai", "best_val_f1"]:
        if c in df_out.columns:
            df_out[c] = df_out[c].apply(lambda x: f"{x*100:.2f}%")
    print(df_out.to_string(index=False))

    # Best per model
    if "test_f1_ai" in df.columns:
        print("\n  BEST PER MODEL:")
        for model in PRIMARY_MODELS:
            sub = df[df["model"] == model]
            if sub.empty:
                continue
            best = sub.loc[sub["test_f1_ai"].idxmax()] if "test_f1_ai" in sub.columns else sub.iloc[0]
            gap = best.get("loss_gap", 0)
            print(f"  {model}: config={best['config']} | dataset={best['dataset']} | "
                  f"F1={best['test_f1_ai']*100:.2f}% | loss_gap={gap:.4f}")


def report_cv():
    print("\n" + "=" * 60)
    print("  CROSS-VALIDATION RESULTS")
    print("=" * 60)
    found = False
    for model in PRIMARY_MODELS:
        for ds in ["medium"]:
            path = RESULTS_DIR / f"cv_summary_{model}_{ds}.csv"
            if path.exists():
                df = pd.read_csv(path)
                print(f"  {model} ({ds}):")
                for col in df.columns:
                    if col.endswith("_mean"):
                        std_col = col.replace("_mean", "_std")
                        std_val = df[std_col].values[0] if std_col in df.columns else 0
                        print(f"    {col.replace('_mean',''):12} = {df[col].values[0]*100:.2f} ± {std_val*100:.2f}%")
                found = True
    if not found:
        print("  No CV results found.")


def report_xai_temp():
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"xai_temperature_results_{model}.csv"
        if path.exists():
            df = pd.read_csv(path)
            print(f"\n" + "=" * 65)
            print(f"  XAI TEMPERATURE — {model}")
            print("=" * 65)
            for metric in ["lime_faithfulness", "attention_faithfulness",
                           "lime_sparsity", "lime_attn_agreement"]:
                if metric in df.columns:
                    summary = df.groupby("temperature")[metric].mean()
                    print(f"  {metric}:")
                    for temp, val in summary.items():
                        print(f"    {temp:10} = {val:.2f}")
        else:
            print(f"[SKIP] xai_temperature_results_{model}.csv not found")


def report_cross_temp():
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"cross_temp_results_{model}.csv"
        if path.exists():
            df = pd.read_csv(path)
            print(f"\n" + "=" * 55)
            print(f"  CROSS-TEMP GENERALIZATION — {model}")
            print("=" * 55)
            for _, row in df.iterrows():
                print(f"  {row['train_temp']} -> {row['test_temp']:6}  "
                      f"Acc={row['test_accuracy']*100:.2f}%  "
                      f"F1(AI)={row['test_f1_ai']*100:.2f}%")


def report_multi_seed():
    for model in PRIMARY_MODELS:
        path = RESULTS_DIR / f"multi_seed_results_{model}.csv"
        if path.exists():
            df = pd.read_csv(path)
            print(f"\n" + "=" * 45)
            print(f"  MULTI-SEED — {model}")
            print("=" * 45)
            for col in ["test_accuracy", "test_f1_ai"]:
                if col in df.columns:
                    vals = df[col].values * 100
                    print(f"  {col:15} = {vals.mean():.2f} ± {vals.std():.2f}")


def report_xai_aopc():
    path = RESULTS_DIR / "xai_aopc_results.csv"
    if path.exists():
        df = pd.read_csv(path)
        print(f"\n" + "=" * 40)
        print("  AOPC RESULTS")
        print("=" * 40)
        print(f"  Mean AOPC: {df['aopc'].mean():.2f}% ± {df['aopc'].std():.2f}%")


def report_baselines():
    print("\n" + "=" * 70)
    print("  CLASSIC ML BASELINE RESULTS")
    print("=" * 70)
    
    # 1. Hold-out results
    path_holdout = RESULTS_DIR / "baseline_holdout_results.csv"
    if path_holdout.exists():
        df_ho = pd.read_csv(path_holdout)
        print("\n  Hold-out Test Set (Medium Dataset T=0.7):")
        cols = ["model", "accuracy", "f1_ai", "f1_human", "auc_roc"]
        df_show = df_ho[cols].copy()
        for c in ["accuracy", "f1_ai", "f1_human"]:
            df_show[c] = df_show[c].apply(lambda x: f"{x*100:.2f}%")
        print(df_show.to_string(index=False))
        
    # 2. CV results
    path_cv = RESULTS_DIR / "baseline_cv_results.csv"
    if path_cv.exists():
        df_cv = pd.read_csv(path_cv)
        print("\n  5-Fold Cross-Validation (Medium Dataset T=0.7):")
        for _, row in df_cv.iterrows():
            print(f"  {row['model']:20}: Accuracy = {row['accuracy_mean']*100:.2f} ± {row['accuracy_std']*100:.2f}%  |  F1(AI) = {row['f1_ai_mean']*100:.2f} ± {row['f1_ai_std']*100:.2f}%")


def main():
    report_tuning()
    report_cv()
    report_xai_temp()
    report_cross_temp()
    report_multi_seed()
    report_xai_aopc()
    report_baselines()
    print("\n\nDone. Copy these tables into your thesis Chapter 4.")


if __name__ == "__main__":
    main()
