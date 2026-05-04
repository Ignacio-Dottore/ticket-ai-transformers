#!/usr/bin/env python3
"""
Threshold sensitivity analysis for the escalation predictor (Stage 1).

Loads the already-trained Stage 1 model and evaluates it across multiple
probability thresholds without re-training. Also generates the PR curve.

Usage:
    PYTHONPATH=. python evaluation/eval_escalation_threshold.py \
        --model-dir results/escalation_predictor/run_20260113_181623

Output:
    - Threshold sensitivity table (precision, recall, F1 for each theta)
    - PR curve saved to results/escalation_predictor/pr_curve.csv
    - ROC curve AUC confirmation
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


THRESHOLDS = [0.25, 0.35, 0.50, 0.75]


def load_model_and_meta(model_dir: Path):
    stage1 = joblib.load(model_dir / "stage1_escalate_vs_not.joblib")
    with open(model_dir / "metadata.json") as f:
        meta = json.load(f)
    return stage1, meta


def rebuild_test_split(meta: dict) -> tuple[list[str], list[int]]:
    """Reproduce the exact test split used during training.

    Supports both split types stored in metadata:
      - "random" (default): stratified random split — same as training.
      - "time": temporal split ordered by date_col; test = most recent
        test_size fraction. This is the methodologically preferred split
        for escalation (avoids data leakage from future tickets).
    """
    cfg = meta["config"]
    input_csv      = cfg["input_csv"]
    text_cols      = cfg["text_cols"]
    label_col      = cfg["label_col"]
    test_size      = cfg.get("test_size", 0.2)
    random_state   = cfg.get("random_state", 42)
    negative_label = cfg.get("negative_label", "not_escalated")
    split_type     = cfg.get("split", "random")
    date_col       = cfg.get("date_col", None)

    print(f"Loading {input_csv}...")
    df = pd.read_csv(input_csv, low_memory=False)

    # Build text (same as training)
    texts_series = df[text_cols].fillna("").astype(str).agg("\n".join, axis=1)

    # Binary label: 1 = escalated, 0 = not escalated
    labels_series = (df[label_col].astype(str) != negative_label).astype(int)

    if split_type == "time":
        if not date_col or date_col not in df.columns:
            raise ValueError(
                f"metadata.json has split='time' but date_col='{date_col}' "
                f"is missing from the CSV. Cannot reproduce temporal split."
            )
        ts = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        valid_mask = ts.notna()
        missing = (~valid_mask).sum()
        if missing > len(df) * 0.3:
            raise ValueError(
                f"Too many missing timestamps in '{date_col}' "
                f"({missing:,}/{len(df):,}). Cannot reproduce temporal split."
            )
        df_valid = df[valid_mask].copy()
        df_valid["_ts"] = ts[valid_mask]
        df_sorted = df_valid.sort_values("_ts")

        cutoff_idx = int(len(df_sorted) * (1 - test_size))
        test_df = df_sorted.iloc[cutoff_idx:]

        X_test = df_sorted[text_cols].iloc[cutoff_idx:].fillna("").astype(str).agg("\n".join, axis=1).tolist()
        y_test = (test_df[label_col].astype(str) != negative_label).astype(int).tolist()
        print(f"Temporal split — test = most recent {test_size:.0%} of data "
              f"(cutoff ticket idx {cutoff_idx:,})")
    else:
        texts = texts_series.tolist()
        labels = labels_series.tolist()
        _, X_test, _, y_test = train_test_split(
            texts, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )

    print(f"Test set: {len(X_test):,} samples "
          f"({sum(y_test):,} escalated, {len(y_test)-sum(y_test):,} not escalated)")
    return X_test, y_test


def evaluate_thresholds(stage1, X_test: list[str], y_test: list[int]) -> pd.DataFrame:
    """Get probabilities once, then sweep thresholds."""
    print("Computing probabilities...")
    proba = stage1.predict_proba(X_test)[:, 1]

    rows = []
    for theta in THRESHOLDS:
        y_pred = (proba >= theta).astype(int)
        p  = precision_score(y_test, y_pred, zero_division=0)
        r  = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        rows.append({"theta": theta, "precision": p, "recall": r, "f1": f1,
                     "predicted_positive": int(y_pred.sum()),
                     "total": len(y_test)})

    return pd.DataFrame(rows), proba


def print_threshold_table(df: pd.DataFrame):
    print("\n" + "=" * 65)
    print("STAGE 1 — THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 65)
    print(f"{'θ':>6}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'Pred +':>8}")
    print("-" * 65)
    for _, row in df.iterrows():
        marker = " ←" if row["theta"] == 0.25 else ""
        print(f"{row['theta']:>6.2f}  {row['precision']:>10.3f}  "
              f"{row['recall']:>8.3f}  {row['f1']:>8.3f}  "
              f"{row['predicted_positive']:>8}{marker}")
    print("-" * 65)
    print("← selected threshold (maximize recall for escalation detection)")
    print("=" * 65)


def save_pr_curve(proba, y_test: list[int], out_dir: Path):
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_test, proba)
    pr_auc = auc(recall_vals, precision_vals)
    roc_auc = roc_auc_score(y_test, proba)

    # Save PR curve data
    pr_df = pd.DataFrame({
        "threshold": np.append(thresholds, 1.0),
        "precision": precision_vals,
        "recall":    recall_vals,
    })
    out_path = out_dir / "pr_curve.csv"
    pr_df.to_csv(out_path, index=False)

    print(f"\n  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print(f"  PR curve saved → {out_path}")
    return pr_auc, roc_auc


def main():
    parser = argparse.ArgumentParser(description="Escalation threshold sensitivity analysis")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("results/escalation_predictor/run_20260113_181623"),
        help="Directory with stage1 joblib + metadata.json",
    )
    args = parser.parse_args()

    if not args.model_dir.exists():
        print(f"ERROR: {args.model_dir} not found")
        return

    stage1, meta = load_model_and_meta(args.model_dir)
    X_test, y_test = rebuild_test_split(meta)

    threshold_df, proba = evaluate_thresholds(stage1, X_test, y_test)
    print_threshold_table(threshold_df)
    save_pr_curve(proba, y_test, args.model_dir)

    # Save threshold table
    out_path = args.model_dir / "threshold_sensitivity.csv"
    threshold_df.to_csv(out_path, index=False)
    print(f"  Threshold table saved → {out_path}")


if __name__ == "__main__":
    main()
