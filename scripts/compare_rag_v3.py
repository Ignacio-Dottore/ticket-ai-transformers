#!/usr/bin/env python3
"""
Compare v3a vs v3b RAG evaluation runs (both generated with temperature=0.0).

Purpose: measure inter-run stability of GPT-4o-mini as judge at temperature=0.0.

Outputs:
  - Per-metric mean and absolute difference between runs
  - Queries that changed faithfulness score between runs
  - Decision: if max metric diff < 0.05, v3a is the official result;
    otherwise report mean(v3a, v3b) with std as judge instability note.

Usage:
    python scripts/compare_rag_v3.py \
        --v3a results/rag_quality_eval_v3a.csv \
        --v3b results/rag_quality_eval_v3b.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


STABILITY_THRESHOLD = 0.05


def bootstrap_ci(values: pd.Series, n: int = 2000, ci: float = 0.95):
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(arr.mean()), float(lo), float(hi)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"query", "faithfulness", "answer_relevance", "context_precision"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: {path} missing columns: {missing}", file=sys.stderr)
        sys.exit(1)
    return df


def compare(v3a: pd.DataFrame, v3b: pd.DataFrame) -> None:
    # Align on query
    merged = v3a[["query", "language", "faithfulness", "answer_relevance", "context_precision"]].merge(
        v3b[["query", "faithfulness", "answer_relevance", "context_precision"]],
        on="query",
        suffixes=("_a", "_b"),
    )

    print("=" * 65)
    print("RAG EVALUATION  v3a vs v3b  (gen_temperature=0.0, judge_temperature=0.0)")
    print("=" * 65)

    metrics = [
        ("faithfulness",       "Faithfulness      (0/1)"),
        ("answer_relevance",   "Answer Relevance  (1–5)"),
        ("context_precision",  "Context Precision (0/1)"),
    ]

    max_diff = 0.0
    rows_for_report = []

    print(f"\n{'Metric':<28} {'v3a mean':>9} {'v3b mean':>9} {'|diff|':>8}  {'stable?':>8}")
    print("-" * 65)
    for col, label in metrics:
        a_m, a_lo, a_hi = bootstrap_ci(merged[f"{col}_a"])
        b_m, b_lo, b_hi = bootstrap_ci(merged[f"{col}_b"])
        diff = abs(a_m - b_m)
        max_diff = max(max_diff, diff)
        stable = "YES" if diff < STABILITY_THRESHOLD else "NO ⚠"
        print(f"  {label:<26} {a_m:>9.3f} {b_m:>9.3f} {diff:>8.3f}  {stable:>8}")
        rows_for_report.append({
            "metric": col,
            "v3a_mean": round(a_m, 3), "v3a_ci_lo": round(a_lo, 3), "v3a_ci_hi": round(a_hi, 3),
            "v3b_mean": round(b_m, 3), "v3b_ci_lo": round(b_lo, 3), "v3b_ci_hi": round(b_hi, 3),
            "abs_diff": round(diff, 3),
            "stable": diff < STABILITY_THRESHOLD,
        })

    # Faithfulness flips between runs
    faith_flips = merged[merged["faithfulness_a"] != merged["faithfulness_b"]]
    print(f"\nFaithfulness flips between v3a and v3b: {len(faith_flips)}/{len(merged)}")
    if not faith_flips.empty:
        for _, r in faith_flips.iterrows():
            print(f"  {str(r['query'])[:60]:<60}  {int(r['faithfulness_a'] if r['faithfulness_a']==r['faithfulness_a'] else -1)} → {int(r['faithfulness_b'] if r['faithfulness_b']==r['faithfulness_b'] else -1)}")

    # Context precision flips
    prec_flips = merged[merged["context_precision_a"] != merged["context_precision_b"]]
    print(f"\nContext Precision flips between v3a and v3b: {len(prec_flips)}/{len(merged)}")
    if not prec_flips.empty:
        for _, r in prec_flips.iterrows():
            print(f"  {str(r['query'])[:60]:<60}  {int(r['context_precision_a'] if r['context_precision_a']==r['context_precision_a'] else -1)} → {int(r['context_precision_b'] if r['context_precision_b']==r['context_precision_b'] else -1)}")

    # By language
    if "language" in merged.columns:
        print("\nBy language (v3a / v3b):")
        for lang, g in merged.groupby("language"):
            fa = g["faithfulness_a"].mean(); fb = g["faithfulness_b"].mean()
            pa = g["context_precision_a"].mean(); pb = g["context_precision_b"].mean()
            print(f"  {lang}  faith={fa:.3f}/{fb:.3f}  prec={pa:.3f}/{pb:.3f}  (n={len(g)})")

    # Decision
    print("\n" + "=" * 65)
    if max_diff < STABILITY_THRESHOLD:
        print(f"DECISION: max metric diff={max_diff:.3f} < {STABILITY_THRESHOLD} → STABLE")
        print("  → Report v3a as official result (validated by v3b cross-run).")
        official = {col: round(v3a[col].mean(), 3) for col, _ in metrics}
        print(f"  Official metrics: faith={official['faithfulness']}  "
              f"rel={v3a['answer_relevance'].mean():.2f}  prec={official['context_precision']}")
    else:
        print(f"DECISION: max metric diff={max_diff:.3f} ≥ {STABILITY_THRESHOLD} → UNSTABLE")
        print("  → Report mean(v3a, v3b) with std as judge instability note.")
        for col, label in metrics:
            avg = (merged[f"{col}_a"].mean() + merged[f"{col}_b"].mean()) / 2
            std = merged[[f"{col}_a", f"{col}_b"]].std(axis=1).mean()
            print(f"  {col}: avg={avg:.3f}  judge_std≈{std:.3f}")

    print("=" * 65)
    return pd.DataFrame(rows_for_report)


def main():
    parser = argparse.ArgumentParser(description="Compare RAG eval v3a vs v3b")
    parser.add_argument("--v3a", type=Path, default=Path("results/rag_quality_eval_v3a.csv"))
    parser.add_argument("--v3b", type=Path, default=Path("results/rag_quality_eval_v3b.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/rag_quality_v3_comparison.csv"))
    args = parser.parse_args()

    for p in (args.v3a, args.v3b):
        if not p.exists():
            print(f"ERROR: {p} not found. Run eval_rag_quality.py first.", file=sys.stderr)
            sys.exit(1)

    v3a = load(args.v3a)
    v3b = load(args.v3b)

    report = compare(v3a, v3b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    print(f"\nComparison table saved → {args.output}")


if __name__ == "__main__":
    main()
