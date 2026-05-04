#!/usr/bin/env python3
"""
Latency and memory benchmark for all TicketAI components (EJE 6).

Measures:
  1. ML triage — priority classifier predict() ×100
  2. ML triage — escalation stage1 predict() ×100
  3. Hybrid search — without reranking (×10 queries)
  4. Hybrid search — with reranking (×10 queries)
  5. Index disk sizes
  6. Index RAM usage (psutil RSS delta)

Usage:
    PYTHONPATH=. python evaluation/eval_latency.py
    PYTHONPATH=. python evaluation/eval_latency.py --output results/latency_report.csv
"""

import argparse
import gc
import os
import statistics
import time
from pathlib import Path

import joblib
import pandas as pd
import psutil

INDEX_DIR = Path("results/indexes")
SOURCES = ["docs", "tickets"]

SAMPLE_TEXTS = [
    "Error al iniciar sesión en SAP después de cambio de contraseña",
    "VPN connection drops every few minutes on Windows 11",
    "No puedo acceder al dashboard después de la actualización",
    "Database timeout when running month-end reports in Oracle",
    "Outlook no sincroniza correos desde el servidor Exchange",
    "Cannot authenticate to Jira with SSO credentials",
    "El servidor de producción está caído desde las 8am",
    "SSL certificate expired on the API gateway endpoint",
    "Problemas de rendimiento en la aplicación móvil de iOS",
    "Docker container fails to start after host reboot",
]

SEARCH_QUERIES = [
    "error dashboard login",
    "vpn conexión lenta",
    "contraseña reset usuario",
    "sincronización falla servidor",
    "certificado SSL vencido",
    "base de datos timeout",
    "permisos acceso denegado",
    "actualización falla deploy",
    "rendimiento lento aplicación",
    "email outlook no funciona",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def bench(fn, n: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "mean_ms": round(statistics.mean(times), 2),
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(sorted(times)[int(len(times) * 0.95)], 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "n": n,
    }


def disk_mb(path: Path) -> float:
    return path.stat().st_size / 1024 / 1024 if path.exists() else 0.0


# ---------------------------------------------------------------------------
# 1. ML Triage benchmarks
# ---------------------------------------------------------------------------

def bench_priority() -> dict:
    model_path = Path("results/priority_predictor/run_20260113_140930/priority_model.joblib")
    if not model_path.exists():
        # Try latest run
        runs = sorted(Path("results/priority_predictor").glob("run_*/priority_model.joblib"))
        if not runs:
            return {"error": "model not found"}
        model_path = runs[-1]

    print(f"  Loading priority model from {model_path.parent.name}...")
    pipeline = joblib.load(model_path)

    texts = SAMPLE_TEXTS * 10  # 100 samples

    def predict():
        pipeline.predict([texts[0]])

    results = bench(predict, n=100)
    results["model"] = "TF-IDF + LogisticRegression (priority)"
    return results


def bench_escalation() -> dict:
    model_path = Path("results/escalation_predictor/run_20260113_181623/stage1_escalate_vs_not.joblib")
    if not model_path.exists():
        return {"error": "model not found"}

    print(f"  Loading escalation stage1 model...")
    pipeline = joblib.load(model_path)

    def predict():
        pipeline.predict([SAMPLE_TEXTS[0]])

    results = bench(predict, n=100)
    results["model"] = "TF-IDF + LogisticRegression (escalation stage1)"
    return results


# ---------------------------------------------------------------------------
# 2. Hybrid search benchmarks (interleaved to neutralize OS cache effects)
# ---------------------------------------------------------------------------

def _load_engine(enable_reranking: bool):
    from src.retrieval.hybrid_search import HybridConfig, HybridSearchEngine, FusionMethod

    config = HybridConfig(
        top_k=10,
        sources=SOURCES,
        fusion_method=FusionMethod.RRF,
        enable_reranking=enable_reranking,
    )
    engine = HybridSearchEngine(config)
    engine.load_model()
    for source in SOURCES:
        engine.load_indexes(
            source_type=source,
            dense_index_path=INDEX_DIR / f"{source}_dense.index",
            dense_metadata_path=INDEX_DIR / f"{source}_dense_metadata.parquet",
            dense_config_path=INDEX_DIR / f"{source}_dense_config.json",
            sparse_index_path=INDEX_DIR / f"{source}_sparse.pkl",
            sparse_metadata_path=INDEX_DIR / f"{source}_sparse_metadata.parquet",
            sparse_config_path=INDEX_DIR / f"{source}_sparse_config.json",
        )
    return engine


def bench_search_both(n_per_query: int = 3) -> tuple[dict, dict]:
    """
    Benchmark no-rerank vs rerank using the SAME queries interleaved.
    Both engines are loaded before measurement starts to equalize cache state.
    Each query is run n_per_query times per engine, alternating engines.
    """
    import statistics

    print("  Loading both engines (no-rerank + rerank)...")
    engine_no  = _load_engine(enable_reranking=False)
    engine_re  = _load_engine(enable_reranking=True)

    # Warm-up: 3 queries each, not measured
    for q in SEARCH_QUERIES[:3]:
        engine_no.search(q, top_k=10, sources=SOURCES)
        engine_re.search(q, top_k=10, sources=SOURCES)

    times_no, times_re = [], []

    # Interleave: for each query run both engines alternately
    queries = (SEARCH_QUERIES * n_per_query)[:len(SEARCH_QUERIES) * n_per_query]
    for q in queries:
        t0 = time.perf_counter()
        engine_no.search(q, top_k=10, sources=SOURCES)
        times_no.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        engine_re.search(q, top_k=10, sources=SOURCES)
        times_re.append((time.perf_counter() - t0) * 1000)

    def stats(times):
        s = sorted(times)
        return {
            "mean_ms": round(statistics.mean(times), 2),
            "median_ms": round(statistics.median(times), 2),
            "p95_ms": round(s[int(len(s) * 0.95)], 2),
            "std_ms": round(statistics.stdev(times), 2),
            "n": len(times),
        }

    del engine_no, engine_re
    gc.collect()
    return stats(times_no), stats(times_re)


# ---------------------------------------------------------------------------
# 3. Index memory usage
# ---------------------------------------------------------------------------

def measure_index_memory() -> list[dict]:
    from src.retrieval.hybrid_search import HybridConfig, HybridSearchEngine, FusionMethod

    rows = []
    for source in SOURCES + ["comments"]:
        dense_path = INDEX_DIR / f"{source}_dense.index"
        sparse_path = INDEX_DIR / f"{source}_sparse.pkl"
        if not dense_path.exists():
            continue

        dense_mb = disk_mb(dense_path)
        sparse_mb = disk_mb(sparse_path)

        gc.collect()
        before_mb = rss_mb()

        config = HybridConfig(top_k=10, sources=[source], fusion_method=FusionMethod.RRF)
        engine = HybridSearchEngine(config)
        engine.load_model()
        engine.load_indexes(
            source_type=source,
            dense_index_path=dense_path,
            dense_metadata_path=INDEX_DIR / f"{source}_dense_metadata.parquet",
            dense_config_path=INDEX_DIR / f"{source}_dense_config.json",
            sparse_index_path=sparse_path,
            sparse_metadata_path=INDEX_DIR / f"{source}_sparse_metadata.parquet",
            sparse_config_path=INDEX_DIR / f"{source}_sparse_config.json",
        )

        after_mb = rss_mb()
        ram_delta_mb = after_mb - before_mb

        rows.append({
            "source": source,
            "dense_disk_mb": round(dense_mb, 1),
            "sparse_disk_mb": round(sparse_mb, 1),
            "total_disk_mb": round(dense_mb + sparse_mb, 1),
            "ram_delta_mb": round(ram_delta_mb, 1),
        })
        print(f"  {source}: disk={dense_mb+sparse_mb:.0f}MB  ram_delta={ram_delta_mb:.0f}MB")

        del engine
        gc.collect()

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TicketAI component latency + memory benchmark")
    parser.add_argument("--output", type=Path, default=Path("results/latency_report.csv"))
    parser.add_argument("--skip-memory", action="store_true", help="Skip memory measurement (faster)")
    parser.add_argument("--skip-rerank", action="store_true", help="Skip reranking benchmark")
    args = parser.parse_args()

    print("=" * 60)
    print("TICKETAI LATENCY & MEMORY BENCHMARK")
    print("=" * 60)

    all_rows = []

    # --- ML Triage ---
    print("\n[1/4] ML Triage — Priority classifier")
    p = bench_priority()
    print(f"  mean={p.get('mean_ms')}ms  median={p.get('median_ms')}ms  p95={p.get('p95_ms')}ms  (n={p.get('n')})")
    all_rows.append({"component": "priority_classifier", **p})

    print("\n[2/4] ML Triage — Escalation stage1")
    e = bench_escalation()
    print(f"  mean={e.get('mean_ms')}ms  median={e.get('median_ms')}ms  p95={e.get('p95_ms')}ms  (n={e.get('n')})")
    all_rows.append({"component": "escalation_stage1", **e})

    # --- Hybrid Search ---
    print("\n[3/4] Hybrid Search (interleaved, same queries, both engines pre-loaded)")
    if not args.skip_rerank:
        s_no, s_re = bench_search_both(n_per_query=3)
        print(f"  [no rerank]   mean={s_no['mean_ms']}ms  p95={s_no['p95_ms']}ms  std={s_no['std_ms']}ms")
        print(f"  [with rerank] mean={s_re['mean_ms']}ms  p95={s_re['p95_ms']}ms  std={s_re['std_ms']}ms")
        overhead = round(s_re['mean_ms'] - s_no['mean_ms'], 1)
        print(f"  Reranking overhead: {overhead:+.1f}ms mean")
    else:
        engine_no = _load_engine(enable_reranking=False)
        # warm-up
        for q in SEARCH_QUERIES[:3]:
            engine_no.search(q, top_k=10, sources=SOURCES)
        import statistics as _stats
        times = []
        for q in SEARCH_QUERIES * 3:
            t0 = time.perf_counter()
            engine_no.search(q, top_k=10, sources=SOURCES)
            times.append((time.perf_counter() - t0) * 1000)
        s_no = {"mean_ms": round(_stats.mean(times), 2), "median_ms": round(_stats.median(times), 2),
                "p95_ms": round(sorted(times)[int(len(times)*0.95)], 2), "n": len(times)}
        s_re = None
        del engine_no; gc.collect()
        print(f"  [no rerank]   mean={s_no['mean_ms']}ms  p95={s_no['p95_ms']}ms")

    all_rows.append({"component": "hybrid_search_no_rerank", **s_no})
    if s_re:
        all_rows.append({"component": "hybrid_search_with_rerank", **s_re})

    # Known values from prior evaluations
    all_rows.append({
        "component": "rag_pipeline_end_to_end",
        "mean_ms": 9679, "median_ms": None, "p95_ms": None,
        "min_ms": 5597, "max_ms": 12842, "n": 5,
        "note": "from eval_agent_flows.py Flow3 (guardrail+search+generate)",
    })
    all_rows.append({
        "component": "guardrail_only",
        "mean_ms": 6, "median_ms": None, "p95_ms": None,
        "min_ms": 1, "max_ms": 41, "n": 8,
        "note": "from eval_agent_flows.py Flow1",
    })

    # --- Index Memory ---
    if not args.skip_memory:
        print("\n[4/4] Index memory usage")
        mem_rows = measure_index_memory()
        mem_df = pd.DataFrame(mem_rows)
        mem_path = args.output.parent / "index_memory_report.csv"
        mem_df.to_csv(mem_path, index=False)
        print(f"\n  Memory report saved → {mem_path}")

    # --- Save latency report ---
    df = pd.DataFrame(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    # --- Print summary ---
    print()
    print("=" * 60)
    print("LATENCY SUMMARY")
    print("=" * 60)
    print(f"{'Component':<35} {'Mean':>8}  {'P95':>8}  {'N':>5}")
    print("-" * 60)
    for _, row in df.iterrows():
        mean = f"{row['mean_ms']:.0f}ms" if pd.notna(row.get('mean_ms')) else "—"
        p95 = f"{row['p95_ms']:.0f}ms" if pd.notna(row.get('p95_ms')) else "—"
        n = str(row.get('n', '')) if pd.notna(row.get('n', None)) else "—"
        print(f"  {row['component']:<33} {mean:>8}  {p95:>8}  {n:>5}")
    print("=" * 60)
    print(f"\nLatency report saved → {args.output}")


if __name__ == "__main__":
    main()
