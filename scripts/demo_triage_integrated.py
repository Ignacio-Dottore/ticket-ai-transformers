#!/usr/bin/env python3
"""
Integrated Ticket Triage Demo

Demonstrates the new TicketTriageSystem that combines:
- Priority prediction (ML)
- Escalation prediction (ML)
- Similar content retrieval (RAG from tickets, docs, comments)
- LLM analysis and validation

This is a simplified demo using the new src/triage module.

Usage:
  # Single ticket analysis (searches tickets + docs by default)
  PYTHONPATH=. python scripts/demo_triage_integrated.py \
    "Dashboard not loading data" \
    --description "After login, dashboard shows blank screen"

  # Interactive mode
  PYTHONPATH=. python scripts/demo_triage_integrated.py --interactive

  # Quick mode (ML only, no RAG/LLM)
  PYTHONPATH=. python scripts/demo_triage_integrated.py \
    "Server timeout error" --quick

  # Disable similar ticket retrieval
  PYTHONPATH=. python scripts/demo_triage_integrated.py \
    "API error" --no-retrieve-similar

  # Search only specific sources
  PYTHONPATH=. python scripts/demo_triage_integrated.py \
    "How to configure sensors?" \
    --sources docs  # Search only documentation

  # Include comments (warning: very large index, may use significant RAM)
  PYTHONPATH=. python scripts/demo_triage_integrated.py \
    "Complex issue" \
    --sources tickets docs comments

  # Specify model directories
  PYTHONPATH=. python scripts/demo_triage_integrated.py \
    "API not responding" \
    --priority-model results/priority_predictor/run_20260113_134716 \
    --escalation-model results/escalation_predictor/run_20260113_140930
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

from src.triage import TicketTriageSystem, TriageConfig
from src.rag import RAGConfig, LLMProvider
from src.rag.llm_client import LLMConfig
from src.retrieval.hybrid_search import HybridConfig, FusionMethod


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def setup_triage_system(args) -> TicketTriageSystem:
    """Initialize and configure the triage system."""

    # Configure RAG pipeline
    hybrid_config = HybridConfig(
        top_k=20,  # Internal retrieval size before re-ranking
        sources=args.sources,  # Configurable sources (tickets, docs, comments)
        fusion_method=FusionMethod.RRF,
    )

    # Get API key
    api_key = None
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        try:
            from src.utils.config import load_yaml_config
            config_path = Path("config/rag.yaml")
            if config_path.exists():
                cfg = load_yaml_config(config_path)
                api_key = cfg.get("llm", {}).get("api_key")
        except Exception as e:
            logger.debug(f"Could not load API key from config: {e}")

    llm_config = LLMConfig(
        provider=LLMProvider(args.provider),
        model=args.model,
        temperature=args.temperature,
        api_key=api_key,
    )

    rag_config = RAGConfig(
        hybrid_config=hybrid_config,
        llm_config=llm_config,
    )

    # Configure triage system
    triage_config = TriageConfig(
        priority_model_dir=Path(args.priority_model) if args.priority_model else None,
        escalation_model_dir=Path(args.escalation_model) if args.escalation_model else None,
        rag_config=rag_config,
        retrieve_similar_tickets=not args.no_retrieve_similar,
        num_similar_tickets=args.num_similar,
        include_llm_analysis=not args.quick,
        extract_actions=True,
    )

    # Initialize system
    logger.info("Initializing Ticket Triage System...")
    system = TicketTriageSystem(triage_config)

    # Load ML models
    logger.info("Loading ML models...")
    system.load_models(auto_find_latest=True)

    # Load RAG (if not quick mode)
    if not args.quick:
        logger.info("Loading RAG pipeline...")
        system.load_rag(
            index_dir=Path(args.index_dir),
            sources=args.sources,
            low_memory_mode=args.low_memory,
        )

    logger.info("Triage system ready!")
    return system


def analyze_single_ticket(system: TicketTriageSystem, args):
    """Analyze a single ticket and display results."""
    logger.info(f"Analyzing ticket: {args.summary}")

    result = system.analyze_ticket(
        summary=args.summary,
        description=args.description,
        issue_type=args.issue_type,
        project_key=args.project_key,
        include_reasoning=not args.quick,
    )

    # Display results
    print("\n")
    print(result.format_output(
        include_similar=not args.no_show_similar,
        include_reasoning=not args.quick,
    ))

    # Save to file if requested
    if args.output_json:
        import json
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        logger.info(f"Results saved to {output_path}")


def interactive_mode(system: TicketTriageSystem, args):
    """Run interactive triage mode."""
    print("\n" + "=" * 80)
    print("INTERACTIVE TICKET TRIAGE SYSTEM")
    print("=" * 80)
    print("\nCommands:")
    print("  /quick         - Toggle quick mode (ML only, no RAG/LLM)")
    print("  /similar       - Toggle similar tickets display")
    print("  /rag           - Toggle RAG on/off (if available)")
    print("  /quit          - Exit")
    print("=" * 80 + "\n")

    quick_mode = args.quick
    show_similar = not args.no_show_similar
    rag_enabled = system.rag_pipeline is not None

    # Show initial status
    print(f"Status: Quick mode: {'ON' if quick_mode else 'OFF'}, "
          f"RAG: {'Available' if rag_enabled else 'Not loaded'}, "
          f"Show similar: {'ON' if show_similar else 'OFF'}")

    while True:
        try:
            summary = input("\nTicket summary> ").strip()

            if not summary:
                continue

            if summary.lower() in ['/quit', 'quit', 'exit']:
                print("Goodbye!")
                break

            if summary == '/quick':
                quick_mode = not quick_mode
                print(f"Quick mode: {'ON (ML only)' if quick_mode else 'OFF (ML + RAG + LLM)'}")
                continue

            if summary == '/similar':
                show_similar = not show_similar
                print(f"Show similar tickets: {'ON' if show_similar else 'OFF'}")
                continue

            if summary == '/rag':
                if system.rag_pipeline is None:
                    # Lazy load RAG if not loaded
                    try:
                        logger.info("Loading RAG pipeline...")
                        system.load_rag(
                            index_dir=Path(args.index_dir),
                            sources=args.sources,
                            low_memory_mode=args.low_memory,
                        )
                        rag_enabled = True
                        print("RAG pipeline loaded successfully!")
                    except Exception as e:
                        logger.error(f"Failed to load RAG: {e}")
                        print(f"Could not load RAG: {e}")
                else:
                    # Toggle RAG on/off by setting config
                    system.config.retrieve_similar_tickets = not system.config.retrieve_similar_tickets
                    system.config.include_llm_analysis = not system.config.include_llm_analysis
                    rag_enabled = system.config.retrieve_similar_tickets
                    print(f"RAG: {'ON' if rag_enabled else 'OFF'}")
                continue

            # Get optional description
            description = input("Description (optional, press Enter to skip)> ").strip()

            # Analyze ticket
            result = system.analyze_ticket(
                summary=summary,
                description=description,
                include_reasoning=not quick_mode and rag_enabled,
            )

            # Display results
            print("\n")
            print(result.format_output(
                include_similar=show_similar and rag_enabled,
                include_reasoning=not quick_mode and rag_enabled,
            ))

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Integrated ticket triage system demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input
    parser.add_argument(
        "summary",
        nargs="?",
        help="Ticket summary (omit for interactive mode)",
    )
    parser.add_argument(
        "--description",
        default="",
        help="Ticket description",
    )
    parser.add_argument(
        "--issue-type",
        default=None,
        help="Issue type (task, bug, story, etc.)",
    )
    parser.add_argument(
        "--project-key",
        default=None,
        help="Project key",
    )

    # Mode
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: ML predictions only, no RAG retrieval or LLM analysis",
    )

    # Model directories
    parser.add_argument(
        "--priority-model",
        default=None,
        help="Priority model directory (auto-finds latest if not specified)",
    )
    parser.add_argument(
        "--escalation-model",
        default=None,
        help="Escalation model directory (auto-finds latest if not specified)",
    )

    # RAG settings
    parser.add_argument(
        "--index-dir",
        default="results/indexes",
        help="RAG indexes directory",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["docs", "tickets", "comments"],
        default=["tickets", "docs"],
        help="RAG sources to search (default: tickets and docs; comments index is very large)",
    )
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Enable low-memory mode for loading large indexes (mmap + minimal metadata)",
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
        help="LLM model name",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="LLM temperature",
    )

    # Display options
    parser.add_argument(
        "--no-retrieve-similar",
        action="store_true",
        help="Disable similar tickets retrieval (enabled by default)",
    )
    parser.add_argument(
        "--num-similar",
        type=int,
        default=5,
        help="Number of similar tickets to retrieve",
    )
    parser.add_argument(
        "--no-show-similar",
        action="store_true",
        help="Hide similar tickets in output (shown by default)",
    )

    # Output
    parser.add_argument(
        "--output-json",
        default=None,
        help="Save result to JSON file",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup system
    system = setup_triage_system(args)

    # Run
    if args.interactive or not args.summary:
        interactive_mode(system, args)
    else:
        analyze_single_ticket(system, args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
