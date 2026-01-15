#!/usr/bin/env python3
"""
Quick test script for the integrated triage system.
Tests ML predictions without requiring RAG/LLM setup.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.triage import TicketTriageSystem, TriageConfig


def test_ml_only():
    """Test ML predictions without RAG."""
    print("=" * 80)
    print("Testing Integrated Triage System (ML only)")
    print("=" * 80)

    # Configure system (no RAG)
    config = TriageConfig(
        retrieve_similar_tickets=False,
        include_llm_analysis=False,
    )

    # Initialize
    print("\n1. Initializing system...")
    system = TicketTriageSystem(config)

    # Load models (auto-find latest)
    print("2. Loading ML models (auto-detecting latest runs)...")
    try:
        system.load_models(auto_find_latest=True)
        print("   ✓ Models loaded successfully")
    except Exception as e:
        print(f"   ✗ Error loading models: {e}")
        print("\n   Make sure you have trained models in:")
        print("   - results/priority_predictor/run_*/")
        print("   - results/escalation_predictor/run_*/")
        return False

    # Test cases
    test_tickets = [
        {
            "summary": "Dashboard not loading data",
            "description": "After login, the dashboard shows a blank screen. No data is displayed.",
        },
        {
            "summary": "Server timeout error",
            "description": "API requests timing out after 30 seconds. Multiple users affected.",
        },
        {
            "summary": "Minor typo in help text",
            "description": "Found a typo in the help documentation. Says 'recieve' instead of 'receive'.",
        },
    ]

    print("\n3. Testing predictions on sample tickets...\n")

    for i, ticket in enumerate(test_tickets, 1):
        print(f"\n{'─' * 80}")
        print(f"Test Case {i}: {ticket['summary']}")
        print(f"{'─' * 80}")

        try:
            result = system.analyze_ticket(
                summary=ticket['summary'],
                description=ticket['description'],
                include_reasoning=False,
            )

            print(f"\n✓ Priority:   {result.priority}")
            print(f"✓ Escalation: {result.escalation}")
            print(f"✓ Processing: {result.processing_time_ms:.0f}ms")

            # Show top predictions
            if result.priority.top_k:
                print("\n  Priority distribution:")
                for pred in result.priority.top_k[:3]:
                    bar = "█" * int(pred['p'] * 20)
                    print(f"    {pred['label']:<8s} {bar} {pred['p']:.1%}")

            if result.escalation.top_k_teams:
                print("\n  Team recommendations:")
                for pred in result.escalation.top_k_teams[:3]:
                    bar = "█" * int(pred['p'] * 20)
                    print(f"    {pred['label']:<15s} {bar} {pred['p']:.1%}")

        except Exception as e:
            print(f"\n✗ Error: {e}")
            return False

    print("\n" + "=" * 80)
    print("✓ All tests passed!")
    print("=" * 80)

    # Show model metrics
    print("\nModel Performance Metrics:")
    metrics = system.get_model_metrics()

    if "priority" in metrics:
        pri_metrics = metrics["priority"].get("metrics", {})
        print(f"\nPriority Model:")
        print(f"  Accuracy:    {pri_metrics.get('accuracy', 0):.1%}")
        print(f"  F1 (macro):  {pri_metrics.get('f1_macro', 0):.1%}")

    if "escalation" in metrics:
        esc_metrics = metrics["escalation"].get("metrics", {})
        stage1 = esc_metrics.get("stage1", {})
        stage2 = esc_metrics.get("stage2", {})
        print(f"\nEscalation Model:")
        print(f"  Stage 1 F1:      {stage1.get('f1', 0):.1%}")
        print(f"  Stage 2 Acc:     {stage2.get('accuracy', 0):.1%}")
        print(f"  Combined Acc:    {esc_metrics.get('combined', {}).get('accuracy', 0):.1%}")

    return True


if __name__ == "__main__":
    success = test_ml_only()
    sys.exit(0 if success else 1)
