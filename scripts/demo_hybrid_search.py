"""
Demo Hybrid Search Script

Demonstrates hybrid semantic + keyword search across documentation, tickets, and comments.

Usage:
    python scripts/demo_hybrid_search.py "your search query"
    python scripts/demo_hybrid_search.py --interactive
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
from src.retrieval.hybrid_search import HybridSearchEngine, HybridConfig, FusionMethod


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _first_value(row: pd.Series, keys: Iterable[str], default: str = "N/A"):
    """Return the first non-null value from the provided keys in the row."""
    for key in keys:
        if key in row and pd.notna(row[key]):
            return row[key]
    return default


def setup_hybrid_engine(
    index_dir: Path = Path("results/indexes"),
    sources: list[str] = None,
    fusion_method: FusionMethod = FusionMethod.RRF,
) -> HybridSearchEngine:
    """Set up the hybrid search engine with loaded indexes."""
    sources = sources or ["docs", "tickets", "comments"]

    config = HybridConfig(
        model_path="models/bge-m3",
        max_seq_len=512,
        top_k=10,
        min_score=0.0,
        sources=sources,
        fusion_method=fusion_method,
        dense_weight=0.7,
        sparse_weight=0.3,
        rrf_k=60,
        dense_top_k=20,
        sparse_top_k=20,
    )

    engine = HybridSearchEngine(config)

    # Load model
    logger.info("Loading embedding model...")
    engine.load_model()

    # Load indexes
    for source in sources:
        dense_index = index_dir / f"{source}_dense.index"
        dense_metadata = index_dir / f"{source}_dense_metadata.parquet"
        dense_config = index_dir / f"{source}_dense_config.json"

        sparse_index = index_dir / f"{source}_sparse.pkl"
        sparse_metadata = index_dir / f"{source}_sparse_metadata.parquet"
        sparse_config = index_dir / f"{source}_sparse_config.json"

        if not dense_index.exists() or not sparse_index.exists():
            logger.warning(f"Indexes not found for {source}, skipping")
            continue

        engine.load_indexes(
            source_type=source,
            dense_index_path=dense_index,
            dense_metadata_path=dense_metadata,
            dense_config_path=dense_config,
            sparse_index_path=sparse_index,
            sparse_metadata_path=sparse_metadata,
            sparse_config_path=sparse_config,
        )

    return engine


def display_results(results, query: str, max_text_len: int = 200):
    """Display hybrid search results."""
    print("\n" + "=" * 80)
    print(f"Query: {query}")
    print("=" * 80)

    if len(results) == 0:
        print("No results found.")
        return

    for idx, row in results.iterrows():
        print(f"\n[{idx + 1}] Hybrid Score: {row['hybrid_score']:.4f} | Source: {row['source'].upper()}")

        # Show individual scores
        if 'dense_score' in row:
            print(f"    Dense: {row.get('dense_score', 0):.4f} (rank {row.get('dense_rank', 'N/A')})", end="")
        if 'sparse_score' in row:
            print(f" | Sparse: {row.get('sparse_score', 0):.4f} (rank {row.get('sparse_rank', 'N/A')})")
        else:
            print()

        print(f"    Fusion: {row.get('fusion_method', 'unknown')}")

        # Display source-specific metadata
        if row['source'] == 'docs':
            print(f"    Doc: {row['doc_id']} (Page {row['page_index']}, Chunk {row['chunk_index']})")
        elif row['source'] == 'tickets':
            ticket_ref = _first_value(row, ["ticket_id", "id", "key"])
            print(f"    Ticket: {ticket_ref}")
            if 'summary' in row:
                print(f"    Summary: {row['summary']}")
        elif row['source'] == 'comments':
            ticket_ref = _first_value(row, ["ticket_id", "id", "key"])
            print(f"    Comment: {row['comment_id']} on Ticket {ticket_ref}")
            if 'author_name' in row:
                print(f"    Author: {row['author_name']}")

        # Display text content
        text_candidates = {
            'docs': ['clean_text'],
            'tickets': ['full_narrative', 'narrative'],
            'comments': ['body_clean'],
        }.get(row['source'], ['text'])

        text_column = next(
            (col for col in text_candidates if col in row and pd.notna(row[col])),
            None,
        )
        if text_column and text_column in row:
            text = str(row[text_column])[:max_text_len]
            if len(str(row[text_column])) > max_text_len:
                text += "..."
            print(f"    Text: {text}")

    print("\n" + "=" * 80)


def interactive_mode(engine: HybridSearchEngine):
    """Run interactive hybrid search mode."""
    print("\n" + "=" * 80)
    print("Interactive Hybrid Search (Dense + Sparse)")
    print("=" * 80)
    print("Combines semantic (embedding) and keyword (BM25) search")
    print("\nCommands:")
    print("  /top <n>       - Set number of results (default: 10)")
    print("  /fusion <m>    - Set fusion method: rrf, weighted, linear")
    print("  /weights <d> <s> - Set dense/sparse weights (default: 0.7 0.3)")
    print("  /sources <s>   - Set sources (e.g., docs tickets)")
    print("  /quit          - Exit")
    print("=" * 80 + "\n")

    top_k = 10
    sources = engine.config.sources
    fusion_method = engine.config.fusion_method

    while True:
        try:
            query = input("\nQuery> ").strip()

            if not query:
                continue

            # Handle commands
            if query.lower() in ['/quit', 'quit', 'exit']:
                print("Goodbye!")
                break

            if query.startswith('/top '):
                try:
                    top_k = int(query.split()[1])
                    print(f"Set top_k to {top_k}")
                except (ValueError, IndexError):
                    print("Usage: /top <number>")
                continue

            if query.startswith('/fusion '):
                try:
                    method = query.split()[1].lower()
                    fusion_method = FusionMethod(method)
                    print(f"Set fusion method to {fusion_method}")
                except (ValueError, IndexError):
                    print("Usage: /fusion <rrf|weighted|linear>")
                continue

            if query.startswith('/weights '):
                try:
                    parts = query.split()
                    dense_w = float(parts[1])
                    sparse_w = float(parts[2])
                    engine.config.dense_weight = dense_w
                    engine.config.sparse_weight = sparse_w
                    print(f"Set weights to dense={dense_w}, sparse={sparse_w}")
                except (ValueError, IndexError):
                    print("Usage: /weights <dense_weight> <sparse_weight>")
                continue

            if query.startswith('/sources '):
                try:
                    sources = query.split()[1:]
                    print(f"Set sources to {sources}")
                except IndexError:
                    print("Usage: /sources <source1> <source2> ...")
                continue

            # Execute hybrid search
            results = engine.search(
                query=query,
                top_k=top_k,
                sources=sources,
                fusion_method=fusion_method,
            )

            display_results(results, query)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid search demo (dense + sparse) for TicketAI"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Search query (omit for interactive mode)",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of results to return",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted", "linear"],
        default="rrf",
        help="Fusion method",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=0.7,
        help="Dense retrieval weight (for weighted/linear fusion)",
    )
    parser.add_argument(
        "--sparse-weight",
        type=float,
        default=0.3,
        help="Sparse retrieval weight (for weighted/linear fusion)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["docs", "tickets", "comments"],
        default=["docs", "tickets", "comments"],
        help="Sources to search",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("results/indexes"),
        help="Directory containing indexes",
    )

    args = parser.parse_args()

    # Set up hybrid search engine
    logger.info("Initializing hybrid search engine...")
    engine = setup_hybrid_engine(
        index_dir=args.index_dir,
        sources=args.sources,
        fusion_method=FusionMethod(args.fusion),
    )

    # Set weights if using weighted fusion
    engine.config.dense_weight = args.dense_weight
    engine.config.sparse_weight = args.sparse_weight

    if len(engine.dense_indexes) == 0 or len(engine.sparse_indexes) == 0:
        logger.error("No indexes loaded. Please build indexes first with run_build_hybrid_indexes.py")
        sys.exit(1)

    logger.info(f"Hybrid search engine ready with {len(engine.dense_indexes)} sources")
    logger.info(f"Fusion method: {args.fusion}")

    # Run search
    if args.interactive or not args.query:
        interactive_mode(engine)
    else:
        results = engine.search(
            query=args.query,
            top_k=args.top_k,
            sources=args.sources,
            fusion_method=FusionMethod(args.fusion),
        )
        display_results(results, args.query)


if __name__ == "__main__":
    main()
