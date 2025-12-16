"""
Build Hybrid Indexes Script

Builds both dense (FAISS) and sparse (BM25) indexes for hybrid retrieval.

Usage:
    python scripts/run_build_hybrid_indexes.py --config config/build_indexes.yaml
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
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build dense and sparse indexes for hybrid search."
    )
    parser.add_argument(
        "--config",
        default="config/build_indexes.yaml",
        help="Path to the YAML config.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["docs", "tickets", "comments"],
        help="Specific sources to index (overrides config)",
    )
    parser.add_argument(
        "--dense-only",
        action="store_true",
        help="Build only dense indexes",
    )
    parser.add_argument(
        "--sparse-only",
        action="store_true",
        help="Build only sparse indexes",
    )
    return parser.parse_args()


def build_indexes_for_source(
    source_name: str,
    embeddings_path: Path,
    metadata_path: Path,
    text_source_path: Path,
    text_column: str,
    output_paths: dict,
    dense_config: IndexConfig,
    sparse_config: BM25Config,
    build_dense: bool = True,
    build_sparse: bool = True,
) -> None:
    """Build and save both dense and sparse indexes for a single source."""
    logger.info(f"=" * 70)
    logger.info(f"Building indexes for {source_name}")
    logger.info(f"=" * 70)

    # Load metadata
    logger.info(f"Loading metadata from {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    logger.info(f"Loaded metadata for {len(metadata):,} records")

    # Load text content and merge with metadata
    logger.info(f"Loading text content from {text_source_path}")
    text_df = pd.read_csv(text_source_path)

    # Merge text content into metadata based on source type
    if source_name == "docs":
        metadata = metadata.merge(
            text_df[["doc_id", "page_index", "chunk_index", text_column]],
            on=["doc_id", "page_index", "chunk_index"],
            how="left",
        )
    elif source_name == "tickets":
        # Tickets use 'id' column instead of 'ticket_id'
        metadata = metadata.merge(
            text_df[["id", text_column]],
            on="id",
            how="left",
        )
    elif source_name == "comments":
        metadata = metadata.merge(
            text_df[["comment_id", text_column]],
            on="comment_id",
            how="left",
        )

    logger.info(f"Merged text content: {len(metadata):,} records")

    # Extract texts for indexing
    texts = metadata[text_column].fillna("").tolist()

    # Create output directory
    Path(output_paths["index_file"]).parent.mkdir(parents=True, exist_ok=True)

    # Build dense index
    if build_dense:
        logger.info(f"\n--- Building DENSE (FAISS) index for {source_name} ---")
        logger.info(f"Loading embeddings from {embeddings_path}")
        embeddings = np.load(embeddings_path)
        logger.info(f"Loaded {len(embeddings):,} embeddings with dimension {embeddings.shape[1]}")

        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) doesn't match "
                f"metadata count ({len(metadata)})"
            )

        dimension = embeddings.shape[1]
        dense_index = VectorIndex(dimension=dimension, config=dense_config)
        dense_index.build(
            embeddings=embeddings,
            metadata=metadata,
            source_type=source_name,
        )

        dense_index.save(
            index_path=Path(output_paths["index_file"]),
            metadata_path=Path(output_paths["metadata_file"]),
            config_path=Path(output_paths["config_file"]),
        )
        logger.info(f"✓ Dense index saved successfully\n")

    # Build sparse index
    if build_sparse:
        logger.info(f"--- Building SPARSE (BM25) index for {source_name} ---")
        sparse_index = SparseIndex(config=sparse_config)
        sparse_index.build(
            texts=texts,
            metadata=metadata,
            source_type=source_name,
        )

        sparse_index.save(
            index_path=Path(output_paths["sparse_index_file"]),
            metadata_path=Path(output_paths["sparse_metadata_file"]),
            config_path=Path(output_paths["sparse_config_file"]),
        )
        logger.info(f"✓ Sparse index saved successfully\n")

    logger.info(f"✓ Successfully built indexes for {source_name}")
    logger.info("")


def main():
    args = parse_args()
    cfg = load_yaml_config(Path(args.config))

    # Set up logging level
    log_level = cfg.get("logging", {}).get("level", "INFO")
    logging.getLogger().setLevel(log_level)

    # Determine which sources to index
    sources = args.sources or cfg.get("sources_to_index", ["docs", "tickets", "comments"])
    logger.info(f"Building indexes for sources: {sources}")

    # Determine which index types to build
    build_dense = not args.sparse_only
    build_sparse = not args.dense_only

    logger.info(f"Building dense indexes: {build_dense}")
    logger.info(f"Building sparse indexes: {build_sparse}")

    # Create dense index config
    dense_cfg = cfg.get("dense_index_config", cfg.get("index_config", {}))
    dense_config = IndexConfig(
        index_type=dense_cfg.get("index_type", "hnsw"),
        metric=dense_cfg.get("metric", "ip"),
        nlist=dense_cfg.get("nlist", 100),
        nprobe=dense_cfg.get("nprobe", 10),
        ef_search=dense_cfg.get("ef_search", 64),
        ef_construction=dense_cfg.get("ef_construction", 40),
        use_gpu=dense_cfg.get("use_gpu", False),
    )

    # Create sparse index config
    sparse_cfg = cfg.get("sparse_index_config", {})
    sparse_config = BM25Config(
        k1=sparse_cfg.get("k1", 1.5),
        b=sparse_cfg.get("b", 0.75),
        tokenizer=sparse_cfg.get("tokenizer", "simple"),
    )

    logger.info(f"Dense config: {dense_config}")
    logger.info(f"Sparse config: {sparse_config}")
    logger.info("")

    # Build indexes for each source
    for source in sources:
        if source not in cfg["embeddings"]:
            logger.warning(f"No configuration found for source '{source}', skipping")
            continue

        if source not in cfg["output"]:
            logger.warning(f"No output configuration found for source '{source}', skipping")
            continue

        try:
            build_indexes_for_source(
                source_name=source,
                embeddings_path=Path(cfg["embeddings"][source]["embeddings_npy"]),
                metadata_path=Path(cfg["embeddings"][source]["metadata_csv"]),
                text_source_path=Path(cfg["embeddings"][source]["text_source_csv"]),
                text_column=cfg["embeddings"][source]["text_column"],
                output_paths=cfg["output"][source],
                dense_config=dense_config,
                sparse_config=sparse_config,
                build_dense=build_dense,
                build_sparse=build_sparse,
            )
        except Exception as e:
            logger.error(f"Failed to build indexes for {source}: {e}", exc_info=True)
            continue

    logger.info("=" * 70)
    logger.info("✓ All indexes built successfully!")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
