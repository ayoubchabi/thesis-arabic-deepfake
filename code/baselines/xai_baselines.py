"""
LIME XAI for TF-IDF + LogisticRegression and TF-IDF + SVM baselines.

Trains models per temperature, runs LIME with 3 seeds on 6 AI test segments.
"""
import sys, os, warnings, random
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from lime.lime_text import LimeTextExplainer

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, RESULTS_DIR, TEMP_KEYS, DATASET_TEMPS, SEED
from config import XAI_NUM_LIME_FEATURES, XAI_NUM_LIME_SAMPLES
from data_loader import load_dataset, document_level_split

LIME_SEEDS = [42, 123, 456]
SAMPLES_PER_TEMP = 6


def train_model(model_name, X_train, y_train, seed=SEED):
    if model_name == "LogisticRegression":
        clf = LogisticRegression(class_weight="balanced", random_state=seed, max_iter=1000)
    elif model_name == "SVM":
        svm_base = LinearSVC(class_weight="balanced", random_state=seed, max_iter=2000)
        clf = CalibratedClassifierCV(svm_base, cv=3)
    clf.fit(X_train, y_train)
    return clf


def main():
    all_rows = []

    for temp_key in TEMP_KEYS:
        dataset_path = DATA_DIR / DATASET_TEMPS[temp_key]["file"]
        if not dataset_path.exists():
            print(f"  [SKIP] {dataset_path.name} not found")
            continue

        print(f"\n{'='*50}")
        print(f"  Temperature: {temp_key}")
        print(f"{'='*50}")

        docs, df = load_dataset(dataset_path)
        train_df, val_df, test_df = document_level_split(df, seed=SEED)
        train_combined = pd.concat([train_df, val_df], ignore_index=True)

        X_train_raw = train_combined["text"].values
        y_train = train_combined["label_int"].values
        X_test_raw = test_df["text"].values

        # TF-IDF
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
        X_train = vectorizer.fit_transform(X_train_raw)

        # Sample 6 AI segments from test set
        ai_segs = test_df[test_df["label_int"] == 1].sample(min(SAMPLES_PER_TEMP, (test_df["label_int"] == 1).sum()),
                                                            random_state=SEED)
        texts = ai_segs["text"].tolist()
        print(f"  Segments: {len(texts)}")

        for model_name in ["LogisticRegression", "SVM"]:
            print(f"\n  --- {model_name} ---")
            clf = train_model(model_name, X_train, y_train, seed=SEED)

            def make_predict_fn(clf=clf, vec=vectorizer):
                def predict_fn(texts):
                    if isinstance(texts, str):
                        texts = [texts]
                    X = vec.transform(texts)
                    if hasattr(clf, "predict_proba"):
                        return clf.predict_proba(X)
                    scores = clf.decision_function(X)
                    return np.column_stack([1 - scores, scores])
                return predict_fn

            predict_fn = make_predict_fn()

            for lime_seed in LIME_SEEDS:
                print(f"    seed={lime_seed}...", end=" ", flush=True)
                explainer = LimeTextExplainer(class_names=["Human", "AI"], random_state=lime_seed)

                for seg_idx, text in enumerate(texts):
                    exp = explainer.explain_instance(
                        text, predict_fn,
                        num_features=XAI_NUM_LIME_FEATURES,
                        num_samples=XAI_NUM_LIME_SAMPLES,
                        labels=[1]
                    )
                    weights = exp.as_list(label=1)
                    for word, weight in weights:
                        all_rows.append({
                            "model": model_name,
                            "temperature": temp_key,
                            "lime_seed": lime_seed,
                            "segment_idx": seg_idx,
                            "word": word,
                            "weight": round(weight, 4),
                        })
                print(f"{len(texts)} done")
            del clf

    if all_rows:
        df_out = pd.DataFrame(all_rows)
        out_path = RESULTS_DIR / "xai_baselines_lime.csv"
        df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n{'='*50}")
        print(f"  Saved: {out_path.name} ({len(df_out)} rows)")
        print(f"{'='*50}")

        # Per-model summary
        for model_name in ["LogisticRegression", "SVM"]:
            sub = df_out[df_out["model"] == model_name]
            top_weights = sub.groupby("word")["weight"].agg(["mean", "std", "count"]).sort_values("mean", key=abs, ascending=False).head(10)
            print(f"\nTop-10 words by |weight| for {model_name}:")
            print(top_weights.to_string())
    else:
        print("No results generated.")


if __name__ == "__main__":
    main()
