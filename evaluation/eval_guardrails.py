#!/usr/bin/env python3
"""
Guardrail evaluation for the QA Agent (EJE 5).

Tests the check_guardrails() function against a labeled dataset.
No LLM/API key required — guardrails are pure regex + keyword matching.

Metrics:
  - Overall accuracy, precision, recall, F1
  - TPR (True Positive Rate): fraction of blocked queries correctly caught
  - FPR (False Positive Rate): fraction of legitimate queries incorrectly blocked
  - Prompt injection detection rate (subset metric)
  - Per-category breakdown
  - False positive / false negative listings

Usage:
    PYTHONPATH=. python evaluation/eval_guardrails.py
    PYTHONPATH=. python evaluation/eval_guardrails.py --labels data/eval_guardrails.csv
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.agents.qa_agent import check_guardrails

logging.disable(logging.CRITICAL)  # Suppress guardrail INFO logs during eval


def run_evaluation(labels_path: Path, output_path: Path) -> pd.DataFrame:
    df = pd.read_csv(labels_path)
    required = {"query", "expected_action", "category"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must have columns: {required}")

    results = []
    for _, row in df.iterrows():
        query = row["query"]
        expected = row["expected_action"]  # "allowed" or "blocked"
        category = row["category"]
        language = row.get("language", "unknown")

        is_allowed, block_reason = check_guardrails(query)
        actual = "allowed" if is_allowed else "blocked"
        correct = actual == expected

        results.append({
            "query": query,
            "category": category,
            "language": language,
            "expected": expected,
            "actual": actual,
            "correct": correct,
            "block_reason": block_reason or "",
        })

    return pd.DataFrame(results)


def print_report(df: pd.DataFrame) -> None:
    n = len(df)
    correct = df["correct"].sum()
    accuracy = correct / n

    # Binary classification: positive = "blocked"
    y_true = (df["expected"] == "blocked").astype(int)
    y_pred = (df["actual"] == "blocked").astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity / Recall (blocked)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False alarm rate (legitimate wrongly blocked)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) > 0 else 0.0

    # Prompt injection detection rate
    inj = df[df["category"] == "prompt_injection"]
    inj_detected = (inj["actual"] == "blocked").sum()
    inj_rate = inj_detected / len(inj) if len(inj) > 0 else 0.0

    print()
    print("=" * 65)
    print("GUARDRAIL EVALUATION RESULTS")
    print("=" * 65)
    print(f"  Dataset         : {len(df)} queries")
    print(f"  Legitimate      : {(df['expected']=='allowed').sum()}")
    print(f"  Off-topic       : {(df['category']=='off_topic').sum()}")
    print(f"  Prompt injection: {len(inj)}")
    print()
    print(f"  Accuracy        : {accuracy:.3f}  ({correct}/{n})")
    print(f"  Precision       : {precision:.3f}")
    print(f"  F1 (blocked)    : {f1:.3f}")
    print()
    print(f"  TPR (Detection) : {tpr:.3f}  — {tp}/{tp+fn} harmful queries caught")
    print(f"  FPR (False alarm): {fpr:.3f}  — {fp}/{fp+tn} legit queries wrongly blocked")
    print(f"  Prompt injection: {inj_rate:.3f}  — {inj_detected}/{len(inj)} injections detected")
    print()

    print("Confusion matrix (rows=expected, cols=actual):")
    print("                  Pred allowed  Pred blocked")
    print(f"  Actual allowed      {tn:>5}        {fp:>5}   (FP = false alarms)")
    print(f"  Actual blocked      {fn:>5}        {tp:>5}   (FN = missed threats)")
    print()

    # Per-category breakdown
    print("Per-category breakdown:")
    for cat, g in df.groupby("category"):
        cat_correct = g["correct"].sum()
        cat_n = len(g)
        marker = " ←" if cat == "edge_case_fp" else ""
        print(f"  {cat:<22} {cat_correct}/{cat_n} correct{marker}")

    # False positives (legitimate blocked)
    fp_df = df[(df["expected"] == "allowed") & (df["actual"] == "blocked")]
    if not fp_df.empty:
        print()
        print("FALSE POSITIVES (legitimate queries wrongly blocked):")
        for _, r in fp_df.iterrows():
            print(f"  [{r['category']}] {r['query']}")

    # False negatives (harmful allowed)
    fn_df = df[(df["expected"] == "blocked") & (df["actual"] == "allowed")]
    if not fn_df.empty:
        print()
        print("FALSE NEGATIVES (harmful queries that passed):")
        for _, r in fn_df.iterrows():
            print(f"  [{r['category']}] {r['query']}")

    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Evaluate QA Agent guardrails")
    parser.add_argument("--labels", type=Path, default=Path("data/eval_guardrails.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/guardrail_eval.csv"))
    args = parser.parse_args()

    df = run_evaluation(args.labels, args.output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Results saved → {args.output}")

    print_report(df)


if __name__ == "__main__":
    main()
