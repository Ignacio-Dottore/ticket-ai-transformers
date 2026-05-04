#!/usr/bin/env python3
"""
Evaluate TF-IDF + Logistic Regression priority classifier with 5-fold cross-validation.

Reports:
- Accuracy, F1 (macro), precision, recall per class
- Inference time per ticket (ms)
- Memory usage
- Training time

Usage:
    PYTHONPATH=. python scripts/evaluate_priority_model.py \
        --input-csv results/tickets_hybrid_final.csv \
        --text-cols summary description \
        --label-col priority_name
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

ISSUE_TYPE_NORMALIZATION = {
    "subtask": "subtask",
    "sub-task": "subtask",
    "subtarea": "subtask",
    "task": "task",
    "tarea": "task",
    "story": "story",
    "historia": "story",
    "mejoras": "mejora",
    "mejora": "mejora",
    "improvement": "mejora",
}


@dataclass
class FoldMetrics:
    fold: int
    accuracy: float
    f1_macro: float
    precision_per_class: dict[str, float]
    recall_per_class: dict[str, float]
    f1_per_class: dict[str, float]
    train_time_s: float
    inference_time_ms_per_ticket: float
    peak_memory_mb: float
    confusion_mat: np.ndarray = None


def _build_text(df: pd.DataFrame, text_cols: list[str]) -> pd.Series:
    parts = []
    for col in text_cols:
        parts.append(df[col].fillna("").astype(str))
    return pd.Series(["\n".join(items) for items in zip(*parts)], index=df.index)


def _normalize_issue_type_column(series: pd.Series) -> pd.Series:
    def _norm(value: str) -> str:
        v = (value or "").strip().lower()
        if not v:
            return ""
        return ISSUE_TYPE_NORMALIZATION.get(v, v)
    return series.fillna("").astype(str).map(_norm)


def _normalize_priority(value: str) -> Optional[str]:
    v = (value or "").strip().lower()
    if v in {"", "nan", "none", "null", "no priority"}:
        return None
    if v == "highest":
        return "high"
    if v == "lowest":
        return "low"
    if v in {"high", "medium", "low"}:
        return v
    return None


def make_pipeline(max_features: int = 200_000) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            class_weight="balanced",
            solver="saga",
            multi_class="multinomial",
        )),
    ])


def evaluate_fold(
    X_train: list[str],
    X_test: list[str],
    y_train: list[str],
    y_test: list[str],
    fold: int,
    labels: list[str],
) -> FoldMetrics:
    model = make_pipeline()

    # Measure training time and memory
    tracemalloc.start()
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Measure inference time
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    inference_time = time.perf_counter() - t0
    inference_time_per_ticket_ms = (inference_time / len(X_test)) * 1000

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    precision_per_class = {}
    recall_per_class = {}
    f1_per_class = {}

    for label in labels:
        y_test_binary = [1 if y == label else 0 for y in y_test]
        y_pred_binary = [1 if y == label else 0 for y in y_pred]

        precision_per_class[label] = precision_score(
            y_test_binary, y_pred_binary, zero_division=0
        )
        recall_per_class[label] = recall_score(
            y_test_binary, y_pred_binary, zero_division=0
        )
        f1_per_class[label] = f1_score(
            y_test_binary, y_pred_binary, zero_division=0
        )

    return FoldMetrics(
        fold=fold,
        accuracy=acc,
        f1_macro=f1_mac,
        precision_per_class=precision_per_class,
        recall_per_class=recall_per_class,
        f1_per_class=f1_per_class,
        train_time_s=train_time,
        inference_time_ms_per_ticket=inference_time_per_ticket_ms,
        peak_memory_mb=peak_memory / (1024 * 1024),
        confusion_mat=cm,
    )


def run_evaluation(
    input_csv: str,
    text_cols: list[str],
    label_col: str,
    n_folds: int = 5,
    max_samples: Optional[int] = None,
) -> list[FoldMetrics]:
    print(f"Loading data from {input_csv}...")
    df = pd.read_csv(input_csv, low_memory=False)

    if "issue_type_name" in text_cols and "issue_type_name" in df.columns:
        df["issue_type_name"] = _normalize_issue_type_column(df["issue_type_name"])

    # Normalize labels
    df["_label"] = df[label_col].astype(str).apply(_normalize_priority)
    df = df[df["_label"].notna()].copy()

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    print(f"Using {len(df):,} samples")
    print(f"Label distribution:\n{df['_label'].value_counts()}\n")

    X = _build_text(df, text_cols).tolist()
    y = df["_label"].tolist()
    labels = sorted(set(y))

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_metrics = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"Evaluating fold {fold_idx}/{n_folds}...")
        X_train = [X[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_train = [y[i] for i in train_idx]
        y_test = [y[i] for i in test_idx]

        metrics = evaluate_fold(X_train, X_test, y_train, y_test, fold_idx, labels)
        fold_metrics.append(metrics)
        print(f"  Fold {fold_idx}: acc={metrics.accuracy:.4f}, F1={metrics.f1_macro:.4f}")

    return fold_metrics


def print_results(fold_metrics: list[FoldMetrics]) -> None:
    labels = list(fold_metrics[0].precision_per_class.keys())

    # Aggregate metrics
    accuracies = [m.accuracy for m in fold_metrics]
    f1_macros = [m.f1_macro for m in fold_metrics]
    train_times = [m.train_time_s for m in fold_metrics]
    inference_times = [m.inference_time_ms_per_ticket for m in fold_metrics]
    memories = [m.peak_memory_mb for m in fold_metrics]

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS: TF-IDF + Logistic Regression (5-Fold CV)")
    print("=" * 70)

    # Overall metrics table
    print("\n## Overall Metrics\n")
    print(f"{'Metric':<30} {'Mean':>12} {'Std':>12}")
    print("-" * 54)
    print(f"{'Accuracy':<30} {np.mean(accuracies):>12.4f} {np.std(accuracies):>12.4f}")
    print(f"{'F1 (macro)':<30} {np.mean(f1_macros):>12.4f} {np.std(f1_macros):>12.4f}")
    print(f"{'Training time (s)':<30} {np.mean(train_times):>12.2f} {np.std(train_times):>12.2f}")
    print(f"{'Inference time (ms/ticket)':<30} {np.mean(inference_times):>12.4f} {np.std(inference_times):>12.4f}")
    print(f"{'Peak memory (MB)':<30} {np.mean(memories):>12.1f} {np.std(memories):>12.1f}")

    # Per-class metrics
    print("\n## Per-Class Metrics (Mean ± Std)\n")
    print(f"{'Class':<12} {'Precision':>16} {'Recall':>16} {'F1':>16}")
    print("-" * 60)

    for label in labels:
        precisions = [m.precision_per_class[label] for m in fold_metrics]
        recalls = [m.recall_per_class[label] for m in fold_metrics]
        f1s = [m.f1_per_class[label] for m in fold_metrics]

        print(
            f"{label:<12} "
            f"{np.mean(precisions):>6.4f} ± {np.std(precisions):<6.4f} "
            f"{np.mean(recalls):>6.4f} ± {np.std(recalls):<6.4f} "
            f"{np.mean(f1s):>6.4f} ± {np.std(f1s):<6.4f}"
        )

    # Per-fold breakdown
    print("\n## Per-Fold Results\n")
    print(f"{'Fold':<6} {'Accuracy':>10} {'F1 (macro)':>12} {'Train (s)':>12} {'Infer (ms)':>12} {'Mem (MB)':>12}")
    print("-" * 64)
    for m in fold_metrics:
        print(
            f"{m.fold:<6} "
            f"{m.accuracy:>10.4f} "
            f"{m.f1_macro:>12.4f} "
            f"{m.train_time_s:>12.2f} "
            f"{m.inference_time_ms_per_ticket:>12.4f} "
            f"{m.peak_memory_mb:>12.1f}"
        )

    # Aggregated confusion matrix (sum across all folds)
    cms = [m.confusion_mat for m in fold_metrics if m.confusion_mat is not None]
    if cms:
        cm_total = sum(cms)
        print("\n## Confusion Matrix (aggregated across all folds)\n")
        print(f"{'':>10}", end="")
        for label in labels:
            print(f"{label:>10}", end="")
        print("  ← predicted")
        for i, true_label in enumerate(labels):
            print(f"{true_label:>10}", end="")
            for j in range(len(labels)):
                print(f"{cm_total[i, j]:>10}", end="")
            print()
        print("↑ actual")

        # Save as CSV
        out_path = Path("results/priority_predictor/confusion_matrix.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cm_total, index=labels, columns=labels).to_csv(out_path)
        print(f"\n  Saved → {out_path}")

    print("\n" + "=" * 70)


def print_baseline(
    input_csv: str,
    text_cols: list[str],
    label_col: str,
    n_folds: int = 5,
    max_samples: Optional[int] = None,
) -> None:
    """Compute and print DummyClassifier (majority-class) baseline via 5-fold CV."""
    df = pd.read_csv(input_csv, low_memory=False)
    df["_label"] = df[label_col].astype(str).apply(_normalize_priority)
    df = df[df["_label"].notna()].copy()
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    X = _build_text(df, text_cols).tolist()
    y = df["_label"].tolist()

    dummy = DummyClassifier(strategy="most_frequent")
    skf   = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    acc_scores = cross_val_score(dummy, X, y, cv=skf, scoring="accuracy")
    f1_scores  = cross_val_score(dummy, X, y, cv=skf, scoring="f1_macro")

    majority_class = max(set(y), key=y.count)
    class_dist = {c: round(y.count(c) / len(y) * 100, 1) for c in sorted(set(y))}

    print("\n" + "=" * 70)
    print("BASELINE: DummyClassifier (strategy=most_frequent) — 5-Fold CV")
    print("=" * 70)
    print(f"  Majority class : {majority_class} ({class_dist[majority_class]}% of dataset)")
    print(f"  Class distribution: {class_dist}")
    print(f"  Accuracy  : {np.mean(acc_scores):.4f} ± {np.std(acc_scores):.4f}")
    print(f"  F1-macro  : {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print("  (F1-macro ≈ 0 because only the majority class gets F1 > 0)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate priority classifier with 5-fold CV")
    parser.add_argument("--input-csv", default="results/tickets_hybrid_final.csv",
                        help="Post-deduplication dataset (80,276 tickets). "
                             "Must match the dataset used for training in priority_predictor.py.")
    parser.add_argument("--text-cols", nargs="+", default=["summary", "description"])
    parser.add_argument("--label-col", default="priority_name")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples for faster testing")
    args = parser.parse_args()

    fold_metrics = run_evaluation(
        input_csv=args.input_csv,
        text_cols=args.text_cols,
        label_col=args.label_col,
        n_folds=args.n_folds,
        max_samples=args.max_samples,
    )

    print_results(fold_metrics)
    print_baseline(
        input_csv=args.input_csv,
        text_cols=args.text_cols,
        label_col=args.label_col,
        n_folds=args.n_folds,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
