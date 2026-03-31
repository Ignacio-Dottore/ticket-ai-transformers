"""
Evaluate hybrid retrieval with a simple precision@k style check.

Expected labels CSV format:
    query,expected,source[,field]
    "problemas dashboard",226634,"tickets","ticket_id"
    "como arreglar water meter",87201,"tickets","ticket_id"

- `expected`: value you expect to see in the result (ID or snippet).
- `source`: one of docs|tickets|comments.
- `field` (optional): column to match against (e.g., ticket_id, doc_id).
  If omitted, the script tries common ID columns or searches the text column.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.retrieval.hybrid_search import HybridConfig, HybridSearchEngine, FusionMethod
from src.retrieval.reranker import get_text_column_for_source


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hybrid search precision@k.")
    parser.add_argument(
        "--labels",
        required=True,
        type=Path,
        help="CSV with columns: query, expected, source[,field]",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("results/indexes"),
        help="Directory containing dense/sparse indexes.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Top-k to evaluate (precision@k).",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted", "linear"],
        default="rrf",
        help="Fusion method to use during evaluation.",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=0.7,
        help="Dense weight for weighted/linear fusion.",
    )
    parser.add_argument(
        "--sparse-weight",
        type=float,
        default=0.3,
        help="Sparse weight for weighted/linear fusion.",
    )
    return parser.parse_args()


def normalize_value(val) -> str:
    """Normalize values for comparison (handle floats like 123.0 -> 123)."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    try:
        # If it looks numeric, drop trailing .0
        if float(s).is_integer():
            return str(int(float(s)))
    except Exception:
        pass
    return s


def is_hit(row: pd.Series, expected: str, match_field: str | None, source: str, text_col: str | None) -> bool:
    """Check whether a single result row matches the expected label."""
    expected_norm = normalize_value(expected)

    if match_field and match_field in row:
        if normalize_value(row[match_field]) == expected_norm:
            return True

    # Common ID fields to try
    for key in ["ticket_id", "id", "key", "doc_id", "comment_id"]:
        if key in row and normalize_value(row[key]) == expected_norm:
            return True

    # Fallback: substring match in text content
    if text_col and text_col in row:
        text_val = str(row[text_col]).lower()
        if expected_norm.lower() in text_val:
            return True

    return False


def main():
    args = parse_args()

    labels = pd.read_csv(args.labels)
    required_cols = {"query", "expected", "source"}
    if not required_cols.issubset(labels.columns):
        raise ValueError(f"Labels file must include columns: {required_cols}")

    sources = labels["source"].dropna().unique().tolist()

    config = HybridConfig(
        top_k=args.k,
        fusion_method=FusionMethod(args.fusion),
        dense_weight=args.dense_weight,
        sparse_weight=args.sparse_weight,
    )
    engine = HybridSearchEngine(config)
    logger.info("Loading embedding model...")
    engine.load_model()

    # Load indexes for sources present in the labels
    for source in sources:
        dense_index = args.index_dir / f"{source}_dense.index"
        dense_metadata = args.index_dir / f"{source}_dense_metadata.parquet"
        dense_config = args.index_dir / f"{source}_dense_config.json"
        sparse_index = args.index_dir / f"{source}_sparse.pkl"
        sparse_metadata = args.index_dir / f"{source}_sparse_metadata.parquet"
        sparse_config = args.index_dir / f"{source}_sparse_config.json"

        engine.load_indexes(
            source_type=source,
            dense_index_path=dense_index,
            dense_metadata_path=dense_metadata,
            dense_config_path=dense_config,
            sparse_index_path=sparse_index,
            sparse_metadata_path=sparse_metadata,
            sparse_config_path=sparse_config,
        )

    total = len(labels)
    hits = 0

    for _, row in labels.iterrows():
        query = row["query"]
        expected = row["expected"]
        source = row["source"]
        match_field = row["field"] if "field" in row and not pd.isna(row["field"]) else None

        results = engine.search(
            query=query,
            top_k=args.k,
            sources=[source],
            fusion_method=FusionMethod(args.fusion),
        )

        text_col = get_text_column_for_source(source, results.columns)
        hit = any(is_hit(result_row, expected, match_field, source, text_col) for _, result_row in results.iterrows())
        hits += int(hit)

        logger.info("Query: %s | source=%s | expected=%s | hit=%s", query, source, expected, hit)

    precision = hits / total if total else 0.0
    print(f"\nPrecision@{args.k}: {precision:.3f} ({hits}/{total})")


if __name__ == "__main__":
    main()
