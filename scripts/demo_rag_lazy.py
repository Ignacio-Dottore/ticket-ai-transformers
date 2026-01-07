"""
RAG with Lazy Loading for Comments

Loads comments index only when user explicitly searches comments.
This avoids loading 707K documents into memory unless needed.

Usage:
    python scripts/demo_rag_lazy.py --interactive

    Then in interactive mode:
    - Normal queries use docs + tickets
    - Use /load_comments to load comments index
    - Use /unload_comments to free memory
"""

import argparse
import logging
import sys
from pathlib import Path

from src.rag import RAGPipeline, RAGConfig, LLMProvider, PromptType
from src.rag.llm_client import LLMConfig
from src.retrieval.hybrid_search import HybridConfig, FusionMethod


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def interactive_mode_lazy(pipeline: RAGPipeline, index_dir: Path):
    """Interactive mode with lazy loading for comments."""
    print("\n" + "=" * 80)
    print("Interactive RAG Pipeline (Lazy Loading)")
    print("=" * 80)
    print("\nCommands:")
    print("  /load_comments    - Load comments index (requires ~4GB RAM)")
    print("  /unload_comments  - Unload comments index to free memory")
    print("  /sources <s>      - Set sources (e.g., docs tickets)")
    print("  /quit             - Exit")
    print("=" * 80 + "\n")

    active_sources = ["docs", "tickets"]
    comments_loaded = False

    while True:
        try:
            query = input("\nQuestion> ").strip()

            if not query:
                continue

            if query.lower() in ['/quit', 'quit', 'exit']:
                print("Goodbye!")
                break

            if query == '/load_comments':
                if comments_loaded:
                    print("Comments already loaded")
                else:
                    print("Loading comments index (this may take a minute)...")
                    try:
                        pipeline.search_engine.load_indexes(
                            source_type="comments",
                            dense_index_path=index_dir / "comments_dense.index",
                            dense_metadata_path=index_dir / "comments_dense_metadata.parquet",
                            dense_config_path=index_dir / "comments_dense_config.json",
                            sparse_index_path=index_dir / "comments_sparse.pkl",
                            sparse_metadata_path=index_dir / "comments_sparse_metadata.parquet",
                            sparse_config_path=index_dir / "comments_sparse_config.json",
                        )
                        comments_loaded = True
                        active_sources.append("comments")
                        print("✓ Comments loaded successfully")
                    except Exception as e:
                        logger.error(f"Failed to load comments: {e}")
                continue

            if query == '/unload_comments':
                if not comments_loaded:
                    print("Comments not loaded")
                else:
                    # Remove from indexes
                    if "comments" in pipeline.search_engine.dense_indexes:
                        del pipeline.search_engine.dense_indexes["comments"]
                    if "comments" in pipeline.search_engine.sparse_indexes:
                        del pipeline.search_engine.sparse_indexes["comments"]
                    if "comments" in active_sources:
                        active_sources.remove("comments")
                    comments_loaded = False
                    print("✓ Comments unloaded")
                    import gc
                    gc.collect()  # Force garbage collection
                continue

            if query.startswith('/sources '):
                try:
                    requested_sources = query.split()[1:]
                    # Only allow loaded sources
                    valid_sources = ["docs", "tickets"]
                    if comments_loaded:
                        valid_sources.append("comments")

                    active_sources = [s for s in requested_sources if s in valid_sources]
                    print(f"Active sources: {active_sources}")

                    if "comments" in requested_sources and not comments_loaded:
                        print("Note: Comments not loaded. Use /load_comments first")
                except IndexError:
                    print("Usage: /sources <source1> <source2>")
                continue

            # Process query with active sources
            print(f"Searching in: {active_sources}")
            response = pipeline.query(
                query=query,
                sources=active_sources,
            )

            # Display response
            print("\n" + "=" * 80)
            print(f"ANSWER:\n{response.answer}")
            print(f"\nSOURCES: {response.num_chunks_used} chunks used")
            if response.citations:
                for cit in response.citations[:5]:
                    print(f"  - {cit['source']}: score {cit['score']:.3f}")
            print("=" * 80)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)


def main():
    # Load environment variables from .env file
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", "-i", action="store_true", default=True)
    parser.add_argument("--index-dir", type=Path, default=Path("results/indexes"))
    args = parser.parse_args()

    # Configure with docs + tickets only initially
    logger.info("Initializing RAG pipeline (docs + tickets)...")

    hybrid_config = HybridConfig(
        sources=["docs", "tickets"],  # Start without comments
        fusion_method=FusionMethod.RRF,
    )

    # Load API key
    import os
    from src.utils.config import load_yaml_config
    api_key = None
    if not os.getenv("OPENAI_API_KEY"):
        try:
            cfg = load_yaml_config(Path("config/rag.yaml"))
            api_key = cfg.get("llm", {}).get("api_key")
        except Exception:
            pass

    llm_config = LLMConfig(
        provider=LLMProvider.OPENAI,
        model="gpt-4o-mini",
        api_key=api_key,
    )

    rag_config = RAGConfig(
        hybrid_config=hybrid_config,
        llm_config=llm_config,
    )

    pipeline = RAGPipeline(rag_config)

    # Load initial indexes (docs + tickets)
    logger.info("Loading docs and tickets indexes...")
    pipeline.load_indexes(index_dir=args.index_dir, sources=["docs", "tickets"])

    logger.info(f"✓ Pipeline ready with {len(pipeline.search_engine.dense_indexes)} sources")
    logger.info("Use /load_comments in interactive mode to load comments when needed")

    interactive_mode_lazy(pipeline, args.index_dir)


if __name__ == "__main__":
    main()
