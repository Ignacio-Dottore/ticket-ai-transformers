"""
RAG Pipeline Demo Script

Demonstrates the full RAG pipeline: retrieval + context + LLM generation.

Usage:
    # Single query
    python scripts/demo_rag.py "how to configure water sensors"

    # Interactive mode
    python scripts/demo_rag.py --interactive

    # With specific LLM provider
    python scripts/demo_rag.py --provider anthropic --model claude-3-5-sonnet-20241022

    # Streaming mode
    python scripts/demo_rag.py --interactive --stream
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


def display_response(response, show_context: bool = False, show_citations: bool = True):
    """Display RAG response in a formatted way."""
    print("\n" + "=" * 80)
    print(f"QUESTION: {response.query}")
    print("=" * 80)

    print(f"\n{'ANSWER:':<12}")
    print(response.answer)

    if show_citations and response.citations:
        print(f"\n{'SOURCES:':<12}")
        for citation in response.citations:
            source_type = citation['source']
            score = citation.get('score', 0)

            if source_type == 'docs':
                print(f"  [{citation['chunk_num']}] Document {citation.get('doc_id')} "
                      f"(Page {citation.get('page_index')}) - Score: {score:.3f}")
            elif source_type == 'tickets':
                print(f"  [{citation['chunk_num']}] Ticket {citation.get('ticket_id')} "
                      f"- Score: {score:.3f}")
            elif source_type == 'comments':
                print(f"  [{citation['chunk_num']}] Comment {citation.get('comment_id')} "
                      f"on Ticket {citation.get('ticket_id')} - Score: {score:.3f}")

    print(f"\n{'METADATA:':<12}")
    print(f"  Prompt type: {response.prompt_type}")
    print(f"  Chunks used: {response.num_chunks_used}")
    print(f"  Total retrieved: {len(response.retrieval_results) if response.retrieval_results is not None else 0}")

    if show_context:
        print(f"\n{'CONTEXT:':<12}")
        print(response.context[:500] + "..." if len(response.context) > 500 else response.context)

    print("\n" + "=" * 80)


def interactive_mode(pipeline: RAGPipeline, stream: bool = False):
    """Run interactive RAG mode."""
    print("\n" + "=" * 80)
    print("Interactive RAG Pipeline")
    print("=" * 80)
    print("\nCommands:")
    print("  /prompt <type>    - Set prompt type (technical_support, troubleshooting, how_to, etc.)")
    print("  /fusion <method>  - Set fusion method (rrf, weighted, linear)")
    print("  /sources <s>      - Set sources (e.g., docs tickets)")
    print("  /context          - Toggle context display")
    print("  /stream           - Toggle streaming mode")
    print("  /quit             - Exit")
    print("=" * 80 + "\n")

    prompt_type = None  # Auto-select
    sources = None  # Use defaults
    fusion_method = None  # Use default
    show_context = False

    while True:
        try:
            query = input("\nQuestion> ").strip()

            if not query:
                continue

            # Handle commands
            if query.lower() in ['/quit', 'quit', 'exit']:
                print("Goodbye!")
                break

            if query.startswith('/prompt '):
                try:
                    pt = query.split()[1].lower()
                    prompt_type = PromptType(pt)
                    print(f"Set prompt type to: {prompt_type}")
                except (ValueError, IndexError):
                    print(f"Invalid prompt type. Options: {[p.value for p in PromptType]}")
                continue

            if query.startswith('/fusion '):
                try:
                    method = query.split()[1].lower()
                    fusion_method = FusionMethod(method)
                    print(f"Set fusion method to: {fusion_method}")
                except (ValueError, IndexError):
                    print("Invalid fusion method. Options: rrf, weighted, linear")
                continue

            if query.startswith('/sources '):
                try:
                    sources = query.split()[1:]
                    print(f"Set sources to: {sources}")
                except IndexError:
                    print("Usage: /sources <source1> <source2> ...")
                continue

            if query == '/context':
                show_context = not show_context
                print(f"Context display: {'ON' if show_context else 'OFF'}")
                continue

            if query == '/stream':
                stream = not stream
                print(f"Streaming mode: {'ON' if stream else 'OFF'}")
                continue

            # Process query
            if stream:
                print("\n" + "=" * 80)
                print(f"QUESTION: {query}")
                print("=" * 80)
                print("\nANSWER:")
                for chunk in pipeline.query_stream(
                    query=query,
                    sources=sources,
                    prompt_type=prompt_type,
                    fusion_method=fusion_method,
                ):
                    print(chunk, end='', flush=True)
                print("\n" + "=" * 80)
            else:
                response = pipeline.query(
                    query=query,
                    sources=sources,
                    prompt_type=prompt_type,
                    fusion_method=fusion_method,
                )
                display_response(response, show_context=show_context)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)


def main():
    # Load environment variables from .env file
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="RAG pipeline demo for TicketAI"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Question to ask (omit for interactive mode)",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic", "local"],
        default="openai",
        help="LLM provider",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="Model name (e.g., gpt-4o-mini, claude-3-5-sonnet-20241022)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="LLM temperature",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of chunks to retrieve",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted", "linear"],
        default="rrf",
        help="Fusion method",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["docs", "tickets", "comments"],
        default=["docs", "tickets", "comments"],
        help="Sources to search",
    )
    parser.add_argument(
        "--prompt-type",
        choices=[p.value for p in PromptType],
        help="Prompt type (auto-selects if not specified)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming mode",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Show retrieved context",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("results/indexes"),
        help="Directory containing indexes",
    )

    args = parser.parse_args()

    # Configure RAG pipeline
    logger.info("Initializing RAG pipeline...")

    hybrid_config = HybridConfig(
        top_k=args.top_k,
        sources=args.sources,
        fusion_method=FusionMethod(args.fusion),
    )

    # Try to load API key from config file if env var not set
    import os
    from src.utils.config import load_yaml_config
    api_key = None
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        try:
            config_path = Path("config/rag.yaml")
            if config_path.exists():
                cfg = load_yaml_config(config_path)
                api_key = cfg.get("llm", {}).get("api_key")
                if api_key:
                    logger.info("Using API key from config file")
        except Exception as e:
            logger.debug(f"Could not load API key from config: {e}")

    llm_config = LLMConfig(
        provider=LLMProvider(args.provider),
        model=args.model,
        temperature=args.temperature,
        streaming=args.stream,
        api_key=api_key,
    )

    rag_config = RAGConfig(
        hybrid_config=hybrid_config,
        llm_config=llm_config,
    )

    pipeline = RAGPipeline(rag_config)

    # Load indexes
    logger.info("Loading indexes...")
    pipeline.load_indexes(index_dir=args.index_dir, sources=args.sources)

    if len(pipeline.search_engine.dense_indexes) == 0:
        logger.error("No indexes loaded. Please build indexes first.")
        sys.exit(1)

    logger.info(f"RAG pipeline ready with {len(pipeline.search_engine.dense_indexes)} sources")
    logger.info(f"LLM: {args.provider}/{args.model}")

    # Run
    if args.interactive or not args.query:
        interactive_mode(pipeline, stream=args.stream)
    else:
        # Single query mode
        prompt_type = PromptType(args.prompt_type) if args.prompt_type else None

        if args.stream:
            print("\n" + "=" * 80)
            print(f"QUESTION: {args.query}")
            print("=" * 80)
            print("\nANSWER:")
            for chunk in pipeline.query_stream(
                query=args.query,
                sources=args.sources,
                prompt_type=prompt_type,
                fusion_method=FusionMethod(args.fusion),
            ):
                print(chunk, end='', flush=True)
            print("\n" + "=" * 80)
        else:
            response = pipeline.query(
                query=args.query,
                sources=args.sources,
                prompt_type=prompt_type,
                fusion_method=FusionMethod(args.fusion),
            )
            display_response(response, show_context=args.show_context)


if __name__ == "__main__":
    main()
