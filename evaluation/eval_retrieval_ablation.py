#!/usr/bin/env python3
"""
Ablation study for hybrid retrieval (4 configurations).

Evaluates:
  1. dense_only   — raw FAISS semantic ranking (bypasses weighted fusion)
  2. sparse_only  — raw BM25 lexical ranking (bypasses weighted fusion)
  3. rrf_hybrid   — RRF fusion (dense + sparse)
  4. weighted_hybrid — weighted score fusion (0.7/0.3)

All K ∈ {1, 3, 5, 10}: Hit Rate, MRR, nDCG, Precision, Recall.

Usage:
    PYTHONPATH=. python evaluation/eval_retrieval_ablation.py \
        --labels data/eval_labels_adversarial.csv \
        --output results/evaluation_ablation.csv
"""

import argparse
import logging
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.retrieval.hybrid_search import HybridConfig, HybridSearchEngine, FusionMethod
from src.retrieval.reranker import get_text_column_for_source

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

K_VALUES = [1, 3, 5, 10]
INDEX_DIR = Path("results/indexes")

# 4-configuration ablation
CONFIGS = [
    {"name": "dense_only",        "mode": "dense_direct"},
    {"name": "sparse_only",       "mode": "sparse_direct"},
    {"name": "rrf_hybrid",        "mode": "hybrid", "fusion": "rrf",      "dense_weight": 0.7, "sparse_weight": 0.3},
    {"name": "weighted_hybrid",   "mode": "hybrid", "fusion": "weighted", "dense_weight": 0.7, "sparse_weight": 0.3},
]


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------

def normalize_value(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    try:
        if float(s).is_integer():
            return str(int(float(s)))
    except Exception:
        pass
    return s


def parse_expected_values(val) -> list[str]:
    if pd.isna(val):
        return []
    if isinstance(val, str):
        parts = [p.strip() for p in re.split(r"\s*\|\|\s*", val) if p.strip()]
        if parts:
            return [normalize_value(p) for p in parts]
    return [normalize_value(val)]


def row_matches(result_row: pd.Series, expected: list[str], match_field: str | None, text_col: str | None) -> bool:
    for exp in expected:
        if match_field and match_field in result_row:
            if normalize_value(result_row[match_field]) == exp:
                return True
        for key in ["ticket_id", "id", "key", "doc_id", "comment_id"]:
            if key in result_row and normalize_value(result_row[key]) == exp:
                return True
        if text_col and text_col in result_row:
            if exp.lower() in str(result_row[text_col]).lower():
                return True
    return False


def ndcg_at_k(rank: int | None, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


# ---------------------------------------------------------------------------
# Engine loader (shared across queries within a config)
# ---------------------------------------------------------------------------

def build_engine(sources: list[str], fusion: str = "rrf",
                 dense_weight: float = 0.7, sparse_weight: float = 0.3,
                 index_dir: Path = INDEX_DIR) -> HybridSearchEngine:
    config = HybridConfig(
        top_k=max(K_VALUES),
        fusion_method=FusionMethod(fusion),
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        enable_reranking=False,
        enable_context=False,
        enable_cache=False,
    )
    engine = HybridSearchEngine(config)
    engine.load_model()
    for source in sources:
        engine.load_indexes(
            source_type=source,
            dense_index_path=index_dir / f"{source}_dense.index",
            dense_metadata_path=index_dir / f"{source}_dense_metadata.parquet",
            dense_config_path=index_dir / f"{source}_dense_config.json",
            sparse_index_path=index_dir / f"{source}_sparse.pkl",
            sparse_metadata_path=index_dir / f"{source}_sparse_metadata.parquet",
            sparse_config_path=index_dir / f"{source}_sparse_config.json",
        )
    return engine


# ---------------------------------------------------------------------------
# Per-query search (3 modes)
# ---------------------------------------------------------------------------

def search_dense_direct(engine: HybridSearchEngine, query: str, source: str, top_k: int) -> pd.DataFrame:
    """Pure dense: FAISS result order (rank 0 = closest), no BM25 involved."""
    if source not in engine.dense_indexes:
        return pd.DataFrame()

    query_vector = engine.encode_query(query)
    _, _, results = engine.dense_indexes[source].search(
        query_vectors=query_vector.reshape(1, -1),
        k=top_k,
    )
    if results.empty:
        return results

    # Sort ascending by L2 distance (FAISS rank order is already correct, but be explicit)
    results = results.sort_values("distance", ascending=True).head(top_k).reset_index(drop=True)
    results["rank"] = range(len(results))
    results["source"] = source
    results["hybrid_score"] = results["score"]
    return results


def search_sparse_direct(engine: HybridSearchEngine, query: str, source: str, top_k: int) -> pd.DataFrame:
    """Pure sparse: BM25 result order (rank 0 = highest BM25), no FAISS involved."""
    if source not in engine.sparse_indexes:
        return pd.DataFrame()

    _, _, results = engine.sparse_indexes[source].search(query=query, k=top_k)
    if results.empty:
        return results

    results = results.sort_values("bm25_score", ascending=False).head(top_k).reset_index(drop=True)
    results["rank"] = range(len(results))
    results["source"] = source
    results["hybrid_score"] = results["bm25_score"]
    return results


def search_hybrid(engine: HybridSearchEngine, query: str, source: str, top_k: int,
                  fusion_method: FusionMethod) -> pd.DataFrame:
    """Full hybrid: weighted or RRF fusion."""
    return engine.search(
        query=query,
        top_k=top_k,
        sources=[source],
        fusion_method=fusion_method,
    )


# ---------------------------------------------------------------------------
# Run one configuration
# ---------------------------------------------------------------------------

def run_config(cfg: dict, labels: pd.DataFrame, index_dir: Path) -> list[dict]:
    print(f"\n  Config: {cfg['name']}  (mode={cfg['mode']})")

    max_k = max(K_VALUES)
    sources = labels["source"].dropna().unique().tolist()

    fusion = cfg.get("fusion", "rrf")
    dense_w = cfg.get("dense_weight", 0.7)
    sparse_w = cfg.get("sparse_weight", 0.3)

    engine = build_engine(sources, fusion=fusion, dense_weight=dense_w,
                          sparse_weight=sparse_w, index_dir=index_dir)

    query_results = []
    query_times = []

    for _, row in labels.iterrows():
        query = row["query"]
        source = row["source"]
        expected = parse_expected_values(row["expected"])
        match_field = (row["field"]
                       if "field" in labels.columns and not pd.isna(row.get("field"))
                       else None)

        if not expected:
            continue

        t0 = time.time()

        if cfg["mode"] == "dense_direct":
            results = search_dense_direct(engine, query, source, max_k)
        elif cfg["mode"] == "sparse_direct":
            results = search_sparse_direct(engine, query, source, max_k)
        else:
            results = search_hybrid(engine, query, source, max_k, FusionMethod(fusion))

        query_times.append(time.time() - t0)

        text_col = get_text_column_for_source(source, results.columns) if not results.empty else None
        hit_rank = None
        for rank_idx, (_, result_row) in enumerate(results.iterrows(), start=1):
            if row_matches(result_row, expected, match_field, text_col):
                hit_rank = rank_idx
                break

        query_results.append(hit_rank)

    avg_time_ms = (sum(query_times) / len(query_times) * 1000) if query_times else 0.0
    n = len(query_results)

    rows = []
    for k in K_VALUES:
        hits = sum(1 for r in query_results if r is not None and r <= k)
        hit_rate = hits / n if n else 0.0
        precision = hit_rate / k
        recall = hit_rate
        mrr = sum(1.0 / r for r in query_results if r is not None and r <= k) / n if n else 0.0
        ndcg_val = sum(ndcg_at_k(r, k) for r in query_results) / n if n else 0.0

        print(f"    K={k:2d}  Hit@K={hit_rate:.3f}  MRR@K={mrr:.3f}  nDCG@K={ndcg_val:.3f}")

        rows.append({
            "fusion_method": cfg["name"],
            "k": k,
            "precision@k": round(precision, 6),
            "recall@k": round(recall, 6),
            "hit_rate@k": round(hit_rate, 6),
            "mrr@k": round(mrr, 6),
            "ndcg@k": round(ndcg_val, 6),
            "queries": n,
            "avg_query_time_ms": round(avg_time_ms, 6),
        })

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Retrieval ablation: 4-method comparison")
    parser.add_argument("--labels", type=Path, default=Path("data/eval_labels_adversarial.csv"))
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation_ablation.csv"))
    args = parser.parse_args()

    labels = pd.read_csv(args.labels)
    print(f"Loaded {len(labels)} evaluation queries from {args.labels}")
    print(f"Sources: {labels['source'].value_counts().to_dict()}")
    if "adversarial_type" in labels.columns:
        print(f"Adversarial types: {labels['adversarial_type'].value_counts().to_dict()}")

    all_rows = []
    for cfg in CONFIGS:
        rows = run_config(cfg, labels, args.index_dir)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nAblation results saved → {args.output}")

    print("\n" + "=" * 75)
    print("ABLATION SUMMARY")
    print("=" * 75)
    print(f"{'Config':<18} {'K':>3}  {'Hit@K':>7}  {'MRR@K':>7}  {'nDCG@K':>7}  {'Prec@K':>7}")
    print("-" * 75)
    for _, row in df.iterrows():
        print(f"{row['fusion_method']:<18} {int(row['k']):>3}  "
              f"{row['hit_rate@k']:>7.3f}  {row['mrr@k']:>7.3f}  "
              f"{row['ndcg@k']:>7.3f}  {row['precision@k']:>7.4f}")
    print("=" * 75)


if __name__ == "__main__":
    main()
