"""
Build Lite Comments Index

Creates a smaller, memory-efficient version of the comments index by:
1. Filtering to only high-quality comments
2. Subsampling to reduce size
3. Focusing on recent, resolved tickets

This allows comments to be used without 15GB RAM requirement.

Usage:
    python scripts/build_lite_comments_index.py --max-comments 50000
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.retrieval.vector_index import VectorIndex, IndexConfig
from src.retrieval.sparse_index import SparseIndex, BM25Config
from src.utils.config import load_yaml_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def filter_comments(
    metadata: pd.DataFrame,
    narratives: pd.DataFrame,
    max_comments: int,
    min_length: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter comments to keep only high-quality ones.

    Args:
        metadata: Comment metadata
        narratives: Comment narratives with body_clean
        max_comments: Maximum number to keep
        min_length: Minimum comment length

    Returns:
        Filtered metadata and narratives
    """
    logger.info(f"Filtering {len(metadata):,} comments")
    logger.info(f"Target: {max_comments:,} comments")

    # Merge to get full info
    merged = metadata.merge(narratives, on="comment_id", how="left")
    logger.info(f"Merged: {len(merged):,} records")

    # Filter 1: Remove very short comments (likely not useful)
    merged['text_length'] = merged['body_clean'].fillna('').str.len()
    merged = merged[merged['text_length'] >= min_length]
    logger.info(f"After min length filter ({min_length} chars): {len(merged):,}")

    # Filter 2: If we have ticket resolution info, prefer comments on resolved tickets
    if 'resolution_date' in merged.columns:
        resolved = merged[merged['resolution_date'].notna()]
        unresolved = merged[merged['resolution_date'].isna()]
        logger.info(f"  Resolved tickets: {len(resolved):,}")
        logger.info(f"  Unresolved tickets: {len(unresolved):,}")

        # Take 80% from resolved, 20% from unresolved
        n_resolved = min(len(resolved), int(max_comments * 0.8))
        n_unresolved = min(len(unresolved), max_comments - n_resolved)

        # Sample by text length (prefer longer, more informative comments)
        merged_resolved = resolved.nlargest(n_resolved, 'text_length')
        merged_unresolved = unresolved.nlargest(n_unresolved, 'text_length')
        merged = pd.concat([merged_resolved, merged_unresolved], ignore_index=True)
    else:
        # Just take top N by length
        merged = merged.nlargest(max_comments, 'text_length')

    logger.info(f"Final filtered: {len(merged):,} comments")

    # Split back into metadata and narratives
    metadata_cols = metadata.columns.tolist()
    narratives_cols = narratives.columns.tolist()

    filtered_metadata = merged[metadata_cols].copy()
    filtered_narratives = merged[narratives_cols].copy()

    return filtered_metadata, filtered_narratives


def main():
    parser = argparse.ArgumentParser(description="Build lite comments index")
    parser.add_argument(
        "--max-comments",
        type=int,
        default=50000,
        help="Maximum number of comments to include (default: 50k, ~10%% of total)",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=50,
        help="Minimum comment length in characters",
    )
    parser.add_argument(
        "--output-suffix",
        default="_lite",
        help="Suffix to add to output files (default: _lite)",
    )
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("BUILDING LITE COMMENTS INDEX")
    logger.info("=" * 70)
    logger.info(f"Max comments: {args.max_comments:,}")
    logger.info(f"Min length: {args.min_length} chars")
    logger.info("")

    # Load config
    cfg = load_yaml_config(Path("config/build_indexes.yaml"))
    comments_cfg = cfg["embeddings"]["comments"]

    # Load full data
    logger.info("Loading comment embeddings...")
    embeddings = np.load(comments_cfg["embeddings_npy"])
    logger.info(f"Loaded {len(embeddings):,} embeddings")

    logger.info("Loading metadata...")
    metadata = pd.read_csv(comments_cfg["metadata_csv"])
    logger.info(f"Loaded {len(metadata):,} metadata records")

    logger.info("Loading narratives...")
    narratives = pd.read_csv(comments_cfg["text_source_csv"])
    logger.info(f"Loaded {len(narratives):,} narrative records")

    # Filter
    filtered_metadata, filtered_narratives = filter_comments(
        metadata=metadata,
        narratives=narratives,
        max_comments=args.max_comments,
        min_length=args.min_length,
    )

    # Get corresponding embeddings
    # Match by index position (assuming metadata and embeddings are aligned)
    comment_ids = filtered_metadata['comment_id'].values
    original_comment_ids = metadata['comment_id'].values

    # Find indices of selected comments
    indices = []
    for cid in comment_ids:
        idx = np.where(original_comment_ids == cid)[0]
        if len(idx) > 0:
            indices.append(idx[0])

    filtered_embeddings = embeddings[indices]
    logger.info(f"Selected {len(filtered_embeddings):,} embeddings")

    # Build indexes
    dense_cfg = cfg.get("dense_index_config", {})
    dense_config = IndexConfig(
        index_type=dense_cfg.get("index_type", "hnsw"),
        metric=dense_cfg.get("metric", "ip"),
        nlist=dense_cfg.get("nlist", 100),
        nprobe=dense_cfg.get("nprobe", 10),
        ef_search=dense_cfg.get("ef_search", 64),
        ef_construction=dense_cfg.get("ef_construction", 40),
        use_gpu=False,
    )

    sparse_cfg = cfg.get("sparse_index_config", {})
    sparse_config = BM25Config(
        k1=sparse_cfg.get("k1", 1.5),
        b=sparse_cfg.get("b", 0.75),
        tokenizer=sparse_cfg.get("tokenizer", "simple"),
    )

    # Merge text into metadata
    merged_meta = filtered_metadata.merge(
        filtered_narratives[["comment_id", "body_clean"]],
        on="comment_id",
        how="left",
    )
    texts = merged_meta["body_clean"].fillna("").tolist()

    # Build dense index
    logger.info("\n--- Building DENSE index ---")
    dense_index = VectorIndex(dimension=filtered_embeddings.shape[1], config=dense_config)
    dense_index.build(
        embeddings=filtered_embeddings,
        metadata=merged_meta,
        source_type="comments",
    )

    output_dir = Path("results/indexes")
    dense_index.save(
        index_path=output_dir / f"comments{args.output_suffix}_dense.index",
        metadata_path=output_dir / f"comments{args.output_suffix}_dense_metadata.parquet",
        config_path=output_dir / f"comments{args.output_suffix}_dense_config.json",
    )
    logger.info("✓ Dense index saved\n")

    # Build sparse index
    logger.info("--- Building SPARSE index ---")
    sparse_index = SparseIndex(config=sparse_config)
    sparse_index.build(
        texts=texts,
        metadata=merged_meta,
        source_type="comments",
    )

    sparse_index.save(
        index_path=output_dir / f"comments{args.output_suffix}_sparse.pkl",
        metadata_path=output_dir / f"comments{args.output_suffix}_sparse_metadata.parquet",
        config_path=output_dir / f"comments{args.output_suffix}_sparse_config.json",
    )
    logger.info("✓ Sparse index saved\n")

    # Summary
    logger.info("=" * 70)
    logger.info("✓ LITE COMMENTS INDEX BUILT SUCCESSFULLY")
    logger.info("=" * 70)
    logger.info(f"Original size: {len(embeddings):,} vectors (~15GB RAM)")
    logger.info(f"Lite size: {len(filtered_embeddings):,} vectors (~{len(filtered_embeddings) * 15 / len(embeddings):.1f}GB RAM)")
    logger.info(f"Reduction: {100 * (1 - len(filtered_embeddings) / len(embeddings)):.1f}%")
    logger.info("")
    logger.info("To use the lite index, rename files:")
    logger.info(f"  mv results/indexes/comments{args.output_suffix}_* results/indexes/comments_*")
    logger.info("Or modify your code to load comments{args.output_suffix} instead of comments")
    logger.info("")


if __name__ == "__main__":
    main()
