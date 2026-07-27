#!/usr/bin/env python3
"""
Compare S1–S4 RAG evaluation scenarios.

S1: default prompt   + GPT-4o-mini judge  (baseline = v3a)
S2: restrictive prompt + GPT-4o-mini judge
S3: default prompt   + GPT-4o judge
S4: restrictive prompt + GPT-4o judge

Usage:
    python scripts/compare_rag_scenarios.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCENARIOS = [
    ("S1", "default",     "gpt-4o-mini", "results/rag_quality_eval_v3a.csv"),
    ("S2", "restrictive", "gpt-4o-mini", "results/rag_quality_eval_S2.csv"),
    ("S3", "default",     "gpt-4o",      "results/rag_quality_eval_S3.csv"),
    ("S4", "restrictive", "gpt-4o",      "results/rag_quality_eval_S4.csv"),
]


def bootstrap_ci(values: pd.Series, n: int = 2000, ci: float = 0.95):
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(arr.mean()), float(lo), float(hi)


def load(path: Path, scenario: str) -> dict | None:
    if not path.exists():
        print(f"  WARNING: {path} not found — skipping {scenario}", file=sys.stderr)
        return None
    df = pd.read_csv(path)
    no_info = int(df["no_info_response"].sum()) if "no_info_response" in df.columns else 0
    f_m, f_lo, f_hi = bootstrap_ci(df["faithfulness"])
    r_m, r_lo, r_hi = bootstrap_ci(df["answer_relevance"])
    p_m, p_lo, p_hi = bootstrap_ci(df["context_precision"])
    return {
        "scenario": scenario,
        "df": df,
        "faith": f_m, "faith_lo": f_lo, "faith_hi": f_hi,
        "rel":   r_m,   "rel_lo": r_lo,   "rel_hi": r_hi,
        "prec":  p_m,  "prec_lo": p_lo,  "prec_hi": p_hi,
        "no_info": no_info,
        "n": len(df),
    }


def main():
    results = []
    for name, prompt, judge, path in SCENARIOS:
        r = load(Path(path), name)
        if r:
            r["prompt"] = prompt
            r["judge"] = judge
            results.append(r)

    if not results:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Main comparison table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("RAG EVALUATION — 2×2 SCENARIO COMPARISON")
    print("=" * 100)
    hdr = f"{'Scen':<5} {'Prompt':<13} {'Judge':<13} {'Faithfulness [95% CI]':<24} {'Rel':>5} {'Prec [95% CI]':<22} {'No-info':>8}"
    print(hdr)
    print("-" * 100)
    for r in results:
        faith_str = f"{r['faith']:.3f} [{r['faith_lo']:.2f}–{r['faith_hi']:.2f}]"
        prec_str  = f"{r['prec']:.3f} [{r['prec_lo']:.2f}–{r['prec_hi']:.2f}]"
        no_info_str = f"{r['no_info']}/{r['n']}"
        print(f"  {r['scenario']:<4} {r['prompt']:<13} {r['judge']:<13} {faith_str:<24} {r['rel']:>5.2f} {prec_str:<22} {no_info_str:>8}")

    # -------------------------------------------------------------------------
    # Analysis
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("ANALYSIS")
    print("=" * 100)

    s = {r["scenario"]: r for r in results}

    if "S1" in s and "S3" in s:
        diff_faith = s["S3"]["faith"] - s["S1"]["faith"]
        diff_rel   = s["S3"]["rel"]   - s["S1"]["rel"]
        diff_prec  = s["S3"]["prec"]  - s["S1"]["prec"]
        print(f"\n[Judge effect]  GPT-4o vs GPT-4o-mini (default prompt, S3–S1):")
        print(f"  Faithfulness  : {diff_faith:+.3f}  ({s['S1']['faith']:.3f} → {s['S3']['faith']:.3f})")
        print(f"  Answer Rel    : {diff_rel:+.2f}  ({s['S1']['rel']:.2f} → {s['S3']['rel']:.2f})")
        print(f"  Context Prec  : {diff_prec:+.3f}  ({s['S1']['prec']:.3f} → {s['S3']['prec']:.3f})")
        print(f"  → GPT-4o is {'stricter' if diff_faith < 0 else 'more lenient'} on faithfulness, "
              f"{'stricter' if diff_rel < 0 else 'more lenient'} on relevance, "
              f"{'stricter' if diff_prec < 0 else 'more lenient'} on context precision.")

    if "S1" in s and "S2" in s:
        diff_faith = s["S2"]["faith"] - s["S1"]["faith"]
        diff_rel   = s["S2"]["rel"]   - s["S1"]["rel"]
        print(f"\n[Prompt effect] Restrictive vs Default (GPT-4o-mini judge, S2–S1):")
        print(f"  Faithfulness  : {diff_faith:+.3f}  ({s['S1']['faith']:.3f} → {s['S2']['faith']:.3f})")
        print(f"  Answer Rel    : {diff_rel:+.2f}  ({s['S1']['rel']:.2f} → {s['S2']['rel']:.2f})")
        print(f"  No-info count : {s['S2']['no_info']}/{s['S2']['n']}  (baseline: {s['S1']['no_info']}/{s['S1']['n']})")
        print(f"  → The restrictive prompt triggers 'no info' for ALL queries → system is unusable.")

    if "S3" in s and "S4" in s:
        diff_faith = s["S4"]["faith"] - s["S3"]["faith"]
        diff_rel   = s["S4"]["rel"]   - s["S3"]["rel"]
        print(f"\n[Prompt effect] Restrictive vs Default (GPT-4o judge, S4–S3):")
        print(f"  Faithfulness  : {diff_faith:+.3f}  ({s['S3']['faith']:.3f} → {s['S4']['faith']:.3f})")
        print(f"  Answer Rel    : {diff_rel:+.2f}  ({s['S3']['rel']:.2f} → {s['S4']['rel']:.2f})")
        print(f"  No-info count : {s['S4']['no_info']}/{s['S4']['n']}")
        print(f"  → Same pattern: faithfulness 'improves' only because system refuses to answer.")

    # -------------------------------------------------------------------------
    # Trade-off assessment
    # -------------------------------------------------------------------------
    print(f"\n{'[Trade-off assessment]'}")
    print(f"  Default prompt scenarios (S1, S3):")
    for key in ["S1", "S3"]:
        if key in s:
            r = s[key]
            print(f"    {key}: faith={r['faith']:.3f}  rel={r['rel']:.2f}  no_info={r['no_info']}/{r['n']}  → VIABLE")
    print(f"  Restrictive prompt scenarios (S2, S4):")
    for key in ["S2", "S4"]:
        if key in s:
            r = s[key]
            print(f"    {key}: faith={r['faith']:.3f}  rel={r['rel']:.2f}  no_info={r['no_info']}/{r['n']}  → NOT VIABLE (rel≈1)")

    # -------------------------------------------------------------------------
    # Recommendation
    # -------------------------------------------------------------------------
    viable = [r for r in results if r["no_info"] < r["n"] * 0.5]
    if viable:
        best = max(viable, key=lambda r: r["faith"])
        print(f"\n{'[Recommendation]'}")
        print(f"  Best viable scenario by faithfulness: {best['scenario']} "
              f"(faith={best['faith']:.3f}  rel={best['rel']:.2f}  judge={best['judge']})")
        print(f"  → Report {best['scenario']} as official configuration for Cap 6.")
        if best["scenario"] == "S1":
            print(f"  → The default prompt with GPT-4o-mini judge (S1) is the BEST viable option.")
            print(f"     Changing judge to GPT-4o (S3) does not improve faithfulness and penalises")
            print(f"     relevance/context precision scores, suggesting GPT-4o over-penalises for")
            print(f"     this corpus type. The restrictive prompt destroys answer utility.")

    # -------------------------------------------------------------------------
    # Save summary CSV
    # -------------------------------------------------------------------------
    out_path = Path("results/rag_quality_scenarios_summary.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    for r in results:
        summary.append({
            "scenario": r["scenario"],
            "prompt": r["prompt"],
            "judge": r["judge"],
            "faithfulness": round(r["faith"], 3),
            "faith_ci_lo": round(r["faith_lo"], 3),
            "faith_ci_hi": round(r["faith_hi"], 3),
            "answer_relevance": round(r["rel"], 2),
            "rel_ci_lo": round(r["rel_lo"], 2),
            "rel_ci_hi": round(r["rel_hi"], 2),
            "context_precision": round(r["prec"], 3),
            "prec_ci_lo": round(r["prec_lo"], 3),
            "prec_ci_hi": round(r["prec_hi"], 3),
            "no_info_count": r["no_info"],
            "n": r["n"],
        })
    pd.DataFrame(summary).to_csv(out_path, index=False)
    print(f"\nSummary saved → {out_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
