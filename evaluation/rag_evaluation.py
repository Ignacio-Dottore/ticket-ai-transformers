"""
Comprehensive RAG evaluation script.

Evaluates both retrieval quality and end-to-end RAG performance.
"""

import argparse
import logging
import re
from pathlib import Path
import time
import pandas as pd
from typing import Dict, List

from src.retrieval.hybrid_search import HybridConfig, HybridSearchEngine, FusionMethod
from src.retrieval.reranker import get_text_column_for_source
from src.rag import RAGPipeline, RAGConfig


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def normalize_value(val) -> str:
    """Normalize values for comparison (handle floats like 123.0 -> 123)."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    try:
        if float(s).is_integer():
            return str(int(float(s)))
    except Exception:
        pass
    return s


def parse_expected_values(val) -> List[str]:
    """Parse the expected column into a list (supports 'a||b' multi-labels)."""
    if pd.isna(val):
        return []
    if isinstance(val, str):
        parts = [p.strip() for p in re.split(r"\s*\|\|\s*", val) if p.strip()]
        if parts:
            return [normalize_value(p) for p in parts]
    return [normalize_value(val)]


def row_matches_expected(row: pd.Series, expected_values: List[str], match_field: str | None, text_col: str | None) -> bool:
    """Return True if the row matches any expected value."""
    if not expected_values:
        return False

    expected_set = set(expected_values)

    if match_field and match_field in row:
        if normalize_value(row[match_field]) in expected_set:
            return True

    for key in ["ticket_id", "id", "key", "doc_id", "comment_id"]:
        if key in row and normalize_value(row[key]) in expected_set:
            return True

    if text_col and text_col in row:
        text_val = str(row[text_col]).lower()
        for expected in expected_set:
            if expected and expected.lower() in text_val:
                return True

    return False


def validate_indexes(index_dir: Path, sources: List[str]) -> None:
    missing: List[Path] = []
    for source in sources:
        candidates = [
            index_dir / f"{source}_dense.index",
            index_dir / f"{source}_dense_metadata.parquet",
            index_dir / f"{source}_dense_config.json",
            index_dir / f"{source}_sparse.pkl",
            index_dir / f"{source}_sparse_metadata.parquet",
            index_dir / f"{source}_sparse_config.json",
        ]
        missing.extend([path for path in candidates if not path.exists()])

    if missing:
        joined = "\n".join(str(p) for p in missing)
        raise FileNotFoundError(f"Missing index files:\n{joined}")


def evaluate_retrieval(
    labels_path: Path,
    index_dir: Path,
    k: int = 10,
    fusion_methods: List[str] = None,
) -> pd.DataFrame:
    """Evaluate retrieval quality with different fusion methods."""

    if fusion_methods is None:
        fusion_methods = ["rrf", "weighted"]

    labels = pd.read_csv(labels_path)

    required_cols = {"query", "expected", "source"}
    if not required_cols.issubset(labels.columns):
        raise ValueError(f"Labels file must include columns: {required_cols}")

    sources = labels["source"].dropna().unique().tolist()
    validate_indexes(index_dir, sources)

    results = []

    for fusion in fusion_methods:
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating with fusion method: {fusion}")
        logger.info(f"{'='*60}\n")

        config = HybridConfig(
            top_k=k,
            fusion_method=FusionMethod(fusion),
            dense_weight=0.7,
            sparse_weight=0.3,
        )

        engine = HybridSearchEngine(config)
        engine.load_model()

        # Load indexes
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

        # Evaluate
        hits = 0
        reciprocal_ranks: List[float] = []
        recall_sum = 0.0
        valid_rows = 0
        per_source = {s: {"hits": 0, "total": 0} for s in sources}
        query_times = []

        for _, row in labels.iterrows():
            query = row["query"]
            source = row["source"]
            expected_values = parse_expected_values(row["expected"])
            match_field = row["field"] if "field" in labels.columns and not pd.isna(row["field"]) else None

            if not expected_values:
                logger.warning("Skipping query with empty expected value: %s", query)
                continue

            valid_rows += 1
            per_source[source]["total"] += 1

            start_time = time.time()
            search_results = engine.search(
                query=query,
                top_k=k,
                sources=[source],
                fusion_method=FusionMethod(fusion),
            )
            query_time = time.time() - start_time
            query_times.append(query_time)

            text_col = get_text_column_for_source(source, search_results.columns)

            hit_rank = None
            matches = 0
            for rank_idx, (_, result_row) in enumerate(search_results.iterrows(), start=1):
                if row_matches_expected(result_row, expected_values, match_field, text_col):
                    matches += 1
                    if hit_rank is None:
                        hit_rank = rank_idx

            if hit_rank is not None:
                hits += 1
                per_source[source]["hits"] += 1

            reciprocal_ranks.append(1.0 / hit_rank if hit_rank else 0.0)
            recall_sum += matches / len(expected_values)

        precision = hits / valid_rows if valid_rows > 0 else 0.0
        recall = recall_sum / valid_rows if valid_rows > 0 else 0.0
        mrr = sum(reciprocal_ranks) / valid_rows if valid_rows > 0 else 0.0
        avg_time = sum(query_times) / len(query_times) if query_times else 0.0

        results.append({
            "fusion_method": fusion,
            "precision@k": precision,
            "recall@k": recall,
            "mrr@k": mrr,
            "hits": hits,
            "total": valid_rows,
            "avg_query_time_ms": avg_time * 1000,
            "k": k,
        })

        logger.info(f"Precision@{k}: {precision:.3f} ({hits}/{valid_rows})")
        logger.info(f"Avg query time: {avg_time*1000:.1f}ms\n")
        for src, stats in per_source.items():
            if stats["total"] == 0:
                continue
            src_precision = stats["hits"] / stats["total"]
            logger.info("  %s precision@%d: %.3f (%d/%d)", src, k, src_precision, stats["hits"], stats["total"])

    return pd.DataFrame(results)


def evaluate_rag_end_to_end(
    test_queries: List[Dict[str, str]],
    config_path: Path,
    index_dir: Path,
) -> pd.DataFrame:
    """Evaluate end-to-end RAG pipeline."""

    logger.info(f"\n{'='*60}")
    logger.info("Evaluating End-to-End RAG Pipeline")
    logger.info(f"{'='*60}\n")

    # Load config and create pipeline
    from src.utils.config import load_yaml_config
    from src.rag.llm_client import LLMConfig, LLMProvider

    cfg = load_yaml_config(config_path)

    hybrid_config = HybridConfig(
        top_k=cfg.get("search", {}).get("top_k", 10),
        sources=cfg.get("search", {}).get("sources", ["docs", "tickets"]),
        fusion_method=FusionMethod(cfg.get("search", {}).get("fusion_method", "rrf")),
    )

    llm_config = LLMConfig(
        provider=LLMProvider(cfg.get("llm", {}).get("provider", "openai")),
        model=cfg.get("llm", {}).get("model", "gpt-4o-mini"),
        temperature=cfg.get("llm", {}).get("temperature", 0.1),
    )

    rag_config = RAGConfig(
        hybrid_config=hybrid_config,
        llm_config=llm_config,
    )

    pipeline = RAGPipeline(rag_config)
    pipeline.load_indexes(index_dir)

    results = []

    for test_case in test_queries:
        query = test_case["query"]

        logger.info(f"\nQuery: {query}")

        # Generate answer
        start_time = time.time()
        response = pipeline.query(query)
        total_time = time.time() - start_time

        logger.info(f"Answer length: {len(response.answer)} chars")
        logger.info(f"Chunks used: {response.num_chunks_used}")
        logger.info(f"Citations: {len(response.citations)}")
        logger.info(f"Total time: {total_time*1000:.1f}ms")

        results.append({
            "query": query,
            "answer_length": len(response.answer),
            "num_chunks": response.num_chunks_used,
            "num_citations": len(response.citations),
            "total_time_ms": total_time * 1000,
            "prompt_type": response.prompt_type.value,
        })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Comprehensive RAG evaluation")
    parser.add_argument(
        "--retrieval-labels",
        type=Path,
        help="CSV file with retrieval test cases",
    )
    parser.add_argument(
        "--rag-queries",
        type=Path,
        help="CSV file with end-to-end RAG test queries (query column required)",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("results/indexes"),
        help="Directory containing indexes",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/rag.yaml"),
        help="RAG configuration file",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Top-k for retrieval evaluation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/evaluation_report.csv"),
        help="Output file for results",
    )

    args = parser.parse_args()

    all_results = {}

    # Retrieval evaluation
    if args.retrieval_labels and args.retrieval_labels.exists():
        retrieval_results = evaluate_retrieval(
            args.retrieval_labels,
            args.index_dir,
            args.k,
        )
        all_results["retrieval"] = retrieval_results
        print("\n" + "="*60)
        print("RETRIEVAL EVALUATION RESULTS")
        print("="*60)
        print(retrieval_results.to_string(index=False))
        print()

    # End-to-end RAG evaluation
    if args.rag_queries and args.rag_queries.exists():
        test_queries_df = pd.read_csv(args.rag_queries)
        test_queries = [{"query": row["query"]} for _, row in test_queries_df.iterrows()]

        rag_results = evaluate_rag_end_to_end(
            test_queries,
            args.config,
            args.index_dir,
        )
        all_results["rag"] = rag_results
        print("\n" + "="*60)
        print("END-TO-END RAG EVALUATION RESULTS")
        print("="*60)
        print(rag_results.to_string(index=False))
        print()

    # Save results
    if all_results:
        args.output.parent.mkdir(parents=True, exist_ok=True)

        if "retrieval" in all_results:
            retrieval_output = args.output.parent / f"{args.output.stem}_retrieval.csv"
            all_results["retrieval"].to_csv(retrieval_output, index=False)
            logger.info(f"Retrieval results saved to {retrieval_output}")

        if "rag" in all_results:
            rag_output = args.output.parent / f"{args.output.stem}_rag.csv"
            all_results["rag"].to_csv(rag_output, index=False)
            logger.info(f"RAG results saved to {rag_output}")


if __name__ == "__main__":
    main()
