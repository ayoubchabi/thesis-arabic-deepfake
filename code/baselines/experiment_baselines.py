"""
Baseline Machine Learning Experiments: TF-IDF + SVM & TF-IDF + Logistic Regression.

This script trains and evaluates classic NLP classifiers on the temperature datasets.
It supports both hold-out test set evaluation and 5-fold cross-validation.

Usage:
    python experiment_baselines.py
"""
import sys
import os
import warnings
import json
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")

# Insert current directory into path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, RESULTS_DIR, SEED, TEMP_KEYS, DATASET_TEMPS
from data_loader import load_dataset, document_level_split, kfold_split


def evaluate_model(model_name, clf, X_train, y_train, X_test, y_test):
    """Train a classifier and return performance metrics on the test set."""
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    # Calculate probability scores for ROC-AUC
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_test)[:, 1]
    elif hasattr(clf, "decision_function"):
        y_proba = clf.decision_function(X_test)
        # Scale decision function to [0, 1] range for stability
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min() + 1e-9)
    else:
        y_proba = y_pred
        
    return {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_ai": round(f1_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "f1_human": round(f1_score(y_test, y_pred, pos_label=0, zero_division=0), 4),
        "precision_ai": round(precision_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "recall_ai": round(recall_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "auc_roc": round(roc_auc_score(y_test, y_proba), 4) if len(np.unique(y_test)) > 1 else 0
    }


def run_holdout_experiments():
    """Run hold-out test evaluations for all available temperature datasets."""
    print("\n" + "="*60)
    print("  EXPERIMENT: Hold-out Test Set Evaluation")
    print("="*60)
    
    results_list = []
    
    for temp_key in TEMP_KEYS:
        dataset_name = DATASET_TEMPS[temp_key]["file"]
        dataset_path = DATA_DIR / dataset_name
        
        if not dataset_path.exists():
            print(f"  [SKIP] Dataset file not found: {dataset_path.name}")
            continue
            
        print(f"\n  Processing dataset: {dataset_path.name} (T={temp_key})")
        docs, df = load_dataset(dataset_path)
        train_df, val_df, test_df = document_level_split(df, seed=SEED)
        
        # Combine Train + Val to form the training set for classic ML
        train_combined = pd.concat([train_df, val_df], ignore_index=True)
        
        X_train_raw = train_combined["text"].values
        y_train = train_combined["label_int"].values
        X_test_raw = test_df["text"].values
        y_test = test_df["label_int"].values
        
        # TF-IDF Feature Extraction
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
        X_train = vectorizer.fit_transform(X_train_raw)
        X_test = vectorizer.transform(X_test_raw)
        
        # 1. Logistic Regression
        lr_clf = LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=1000)
        lr_metrics = evaluate_model("LogisticRegression", lr_clf, X_train, y_train, X_test, y_test)
        lr_metrics["temperature"] = temp_key
        results_list.append(lr_metrics)
        print(f"    Logistic Regression F1 (AI): {lr_metrics['f1_ai']*100:.2f}% | Accuracy: {lr_metrics['accuracy']*100:.2f}%")
        
        # 2. Linear SVM (Calibrated for probability metrics)
        svm_base = LinearSVC(class_weight="balanced", random_state=SEED, max_iter=2000)
        svm_clf = CalibratedClassifierCV(svm_base, cv=3)
        svm_metrics = evaluate_model("SVM", svm_clf, X_train, y_train, X_test, y_test)
        svm_metrics["temperature"] = temp_key
        results_list.append(svm_metrics)
        print(f"    Linear SVM          F1 (AI): {svm_metrics['f1_ai']*100:.2f}% | Accuracy: {svm_metrics['accuracy']*100:.2f}%")
        
    if results_list:
        df_res = pd.DataFrame(results_list)
        out_path = RESULTS_DIR / "baseline_holdout_results.csv"
        df_res.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n  [SUCCESS] Hold-out results saved to: {out_path.name}")


def run_cv_experiments(n_folds=5):
    """Run 5-Fold Cross-Validation on the Medium dataset."""
    print("\n" + "="*60)
    print(f"  EXPERIMENT: K={n_folds} Document-Level Cross-Validation (Medium Dataset)")
    print("="*60)
    
    dataset_name = DATASET_TEMPS["medium"]["file"]
    dataset_path = DATA_DIR / dataset_name
    
    if not dataset_path.exists():
        print(f"  [SKIP] Medium dataset file not found for CV: {dataset_path.name}")
        return
        
    docs, df = load_dataset(dataset_path)
    
    models = {
        "LogisticRegression": lambda: LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=1000),
        "SVM": lambda: CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=SEED, max_iter=2000), cv=3)
    }
    
    cv_records = []
    
    for model_name, model_fn in models.items():
        print(f"\n  Running {n_folds}-Fold CV for {model_name}...")
        fold_results = []
        
        for fold_idx, train_df, val_df in kfold_split(df, n_folds, seed=SEED):
            X_train_raw = train_df["text"].values
            y_train = train_df["label_int"].values
            X_val_raw = val_df["text"].values
            y_val = val_df["label_int"].values
            
            # Extract features inside fold to prevent data leakage
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
            X_train = vectorizer.fit_transform(X_train_raw)
            X_val = vectorizer.transform(X_val_raw)
            
            clf = model_fn()
            metrics = evaluate_model(model_name, clf, X_train, y_train, X_val, y_val)
            metrics["fold"] = fold_idx
            fold_results.append(metrics)
            
        df_fold = pd.DataFrame(fold_results)
        print(f"    Average Accuracy: {df_fold['accuracy'].mean()*100:.2f} ± {df_fold['accuracy'].std()*100:.2f}%")
        print(f"    Average F1 (AI):  {df_fold['f1_ai'].mean()*100:.2f} ± {df_fold['f1_ai'].std()*100:.2f}%")
        
        # Save summary
        summary = {
            "model": model_name,
            "dataset": "medium",
            "n_folds": n_folds
        }
        for col in ["accuracy", "f1_ai", "f1_human", "precision_ai", "recall_ai", "auc_roc"]:
            summary[f"{col}_mean"] = round(df_fold[col].mean(), 4)
            summary[f"{col}_std"] = round(df_fold[col].std(), 4)
        cv_records.append(summary)
        
    if cv_records:
        df_cv = pd.DataFrame(cv_records)
        out_path = RESULTS_DIR / "baseline_cv_results.csv"
        df_cv.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n  [SUCCESS] CV summary results saved to: {out_path.name}")


def main():
    run_holdout_experiments()
    run_cv_experiments(n_folds=5)
    print("\nBaseline experiments completed.")


if __name__ == "__main__":
    main()
