"""
Shared data loading and document-level stratified split.

All experiments use this module so every run gets the SAME train/val/test split
for a given seed. This guarantees fair comparison across models and configs.
"""
import json, random, sys, os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TRAIN_RATIO, VAL_RATIO, DISTORTION_TYPES, SEED as DEFAULT_SEED


def load_dataset(path: Path):
    """Load JSONL dataset. Returns documents list and DataFrame of all segments."""
    documents = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                documents.append(json.loads(line))

    all_segments = []
    for doc in documents:
        doc_id = doc["doc_id"]
        domain = doc.get("domain", "unknown")
        for seg in doc["segments"]:
            seg["doc_id"] = doc_id
            if "domain" not in seg:
                seg["domain"] = domain
            all_segments.append(seg)

    df = pd.DataFrame(all_segments)
    df["label_int"] = df["label"].map({"Human": 0, "AI": 1})
    df["generation_failed"] = df.get("generation_failed", False).astype(bool)

    return documents, df


def document_level_split(df: pd.DataFrame, seed: int = DEFAULT_SEED):
    """Document-level tier-based stratified split (identical to original project).
    
    Groups documents by AI-ratio (low < 15%, medium 15-30%, high > 30%),
    shuffles within each tier, and splits 70/15/15.
    Returns train_df, val_df, test_df with no overlapping doc_ids.
    """
    doc_stats = df.groupby("doc_id").agg(
        total=("label_int", "count"), ai_count=("label_int", "sum")
    ).reset_index()
    doc_stats["ai_ratio"] = doc_stats["ai_count"] / doc_stats["total"]
    doc_stats["ai_tier"] = doc_stats["ai_ratio"].apply(
        lambda r: "low" if r < 0.15 else ("medium" if r <= 0.30 else "high")
    )

    train_docs, val_docs, test_docs = [], [], []
    for tier in ["low", "medium", "high"]:
        tier_docs = doc_stats[doc_stats["ai_tier"] == tier]["doc_id"].tolist()
        random.seed(seed)
        random.shuffle(tier_docs)
        n = len(tier_docs)
        n_train = max(1, int(TRAIN_RATIO * n))
        n_val = max(1, int(VAL_RATIO * n))
        train_docs.extend(tier_docs[:n_train])
        val_docs.extend(tier_docs[n_train:n_train + n_val])
        test_docs.extend(tier_docs[n_train + n_val:])

    train_set, val_set, test_set = set(train_docs), set(val_docs), set(test_docs)
    assert train_set.isdisjoint(val_set), "Leakage: train ∩ val"
    assert train_set.isdisjoint(test_set), "Leakage: train ∩ test"
    assert val_set.isdisjoint(test_set), "Leakage: val ∩ test"

    train_df = df[df["doc_id"].isin(train_set)].reset_index(drop=True)
    val_df = df[df["doc_id"].isin(val_set)].reset_index(drop=True)
    test_df = df[df["doc_id"].isin(test_set)].reset_index(drop=True)

    for name, sdf in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        n_ai = (sdf["label_int"] == 1).sum()
        print(f"  {name}: {len(sdf)} segs, {n_ai} AI ({n_ai/len(sdf)*100:.1f}%)")

    return train_df, val_df, test_df


def kfold_split(df: pd.DataFrame, n_folds: int = 5, seed: int = DEFAULT_SEED):
    """Generate stratified folds for K-Fold CV.
    
    Groups documents by AI-ratio tier, distributes across folds.
    Yields (train_df, val_df) tuples.
    """
    doc_stats = df.groupby("doc_id").agg(
        total=("label_int", "count"), ai_count=("label_int", "sum")
    ).reset_index()
    doc_stats["ai_ratio"] = doc_stats["ai_count"] / doc_stats["total"]
    doc_stats["ai_tier"] = doc_stats["ai_ratio"].apply(
        lambda r: "low" if r < 0.15 else ("medium" if r <= 0.30 else "high")
    )

    fold_docs = {i: [] for i in range(n_folds)}
    for tier in ["low", "medium", "high"]:
        tier_docs = doc_stats[doc_stats["ai_tier"] == tier]["doc_id"].tolist()
        random.seed(seed)
        random.shuffle(tier_docs)
        for i, doc_id in enumerate(tier_docs):
            fold_docs[i % n_folds].append(doc_id)

    for fold_idx in range(n_folds):
        val_set = set(fold_docs[fold_idx])
        train_set = set()
        for i in range(n_folds):
            if i != fold_idx:
                train_set.update(fold_docs[i])

        assert train_set.isdisjoint(val_set), f"Leakage in fold {fold_idx}"

        yield fold_idx, df[df["doc_id"].isin(train_set)].reset_index(drop=True), \
              df[df["doc_id"].isin(val_set)].reset_index(drop=True)


def get_test_segments_df(df: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Convenience: return only the test set segments."""
    _, _, test_df = document_level_split(df, seed)
    return test_df


def print_split_summary(train_df, val_df, test_df):
    print(f"\n  Split sizes:")
    print(f"    Train: {len(train_df)} segs  "
          f"({(train_df['label_int']==1).mean()*100:.1f}% AI)")
    print(f"    Val:   {len(val_df)} segs  "
          f"({(val_df['label_int']==1).mean()*100:.1f}% AI)")
    print(f"    Test:  {len(test_df)} segs  "
          f"({(test_df['label_int']==1).mean()*100:.1f}% AI)")
