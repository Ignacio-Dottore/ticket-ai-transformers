#!/usr/bin/env python3
"""
Compare context_precision before/after the cross-lingual prompt fix.
Run after: OPENAI_API_KEY=<key> PYTHONPATH=. python evaluation/eval_rag_quality.py \
               --queries data/eval_rag_queries.csv --output results/rag_quality_eval_v2.csv
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

v1 = Path("results/rag_quality_eval.csv")
v2 = Path("results/rag_quality_eval_v2.csv")

if not v2.exists():
    print("results/rag_quality_eval_v2.csv not found — run the eval first.")
    sys.exit(1)

d1 = pd.read_csv(v1)
d2 = pd.read_csv(v2)

metrics = ["faithfulness", "answer_relevance", "context_precision"]

def ci(vals, n_iter=10000):
    arr = vals.dropna().to_numpy(dtype=float)
    if len(arr) == 0: return float("nan"), float("nan"), float("nan")
    np.random.seed(42)
    means = np.random.choice(arr, (n_iter, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

print("=" * 72)
print("CONTEXT_PRECISION PROMPT FIX — before vs after comparison")
print("=" * 72)

for group_col, group_vals in [("overall", [None]), ("language", ["es", "en"])]:
    for gval in group_vals:
        if gval is None:
            g1, g2, label = d1, d2, "overall"
        else:
            g1 = d1[d1["language"] == gval]
            g2 = d2[d2["language"] == gval]
            label = f"language={gval}"

        print(f"\n  [{label}]  n={len(g1)}")
        print(f"  {'Metric':<22} {'v1 (pre-fix)':>16} {'v2 (post-fix)':>16} {'Δ':>8}")
        print("  " + "-" * 64)
        for col in metrics:
            m1, lo1, hi1 = ci(g1[col])
            m2, lo2, hi2 = ci(g2[col])
            delta = m2 - m1
            print(f"  {col:<22} {m1:>6.3f} [{lo1:.2f}–{hi1:.2f}]"
                  f"  {m2:>6.3f} [{lo2:.2f}–{hi2:.2f}]"
                  f"  {delta:>+7.3f}")

print()
print("Diagnosis:")
prec_es_v1 = d1[d1["language"]=="es"]["context_precision"].mean()
prec_es_v2 = d2[d2["language"]=="es"]["context_precision"].mean()
delta_es = prec_es_v2 - prec_es_v1
if delta_es > 0.10:
    print(f"  ES precision changed by {delta_es:+.3f} → prompt bug also affected ES queries.")
    print("  Revise Anomaly 7.1 diagnosis: calibration issue was cross-lingual, not only ES-specific.")
else:
    print(f"  ES precision changed by {delta_es:+.3f} → prompt fix had minimal ES impact.")
    print("  Anomaly 7.1 diagnosis stands: gap due to chunking + judge over-strictness, not language bug.")

print("=" * 72)
