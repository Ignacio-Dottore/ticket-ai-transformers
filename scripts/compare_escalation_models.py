#!/usr/bin/env python3
"""
Compare old vs new escalation models on the same test cases.

Shows the improvement from retraining with balanced data.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.triage import TicketTriageSystem, TriageConfig


def test_model(model_dir: Path, model_name: str):
    """Test a specific model version."""
    print(f"\n{'=' * 80}")
    print(f"Testing: {model_name}")
    print(f"Model: {model_dir}")
    print(f"{'=' * 80}")

    # Configure system (no RAG, just ML)
    config = TriageConfig(
        escalation_model_dir=model_dir,
        retrieve_similar_tickets=False,
        include_llm_analysis=False,
    )

    # Initialize and load
    system = TicketTriageSystem(config)
    system.load_models(auto_find_latest=False)

    # Test cases designed to need escalation
    test_cases = [
        {
            "summary": "Production database connection timeout",
            "description": "Multiple users reporting timeout errors when accessing dashboard. Database server appears to be unresponsive. Affecting all production users.",
            "expected": "Should escalate - BBDD/Servidores",
        },
        {
            "summary": "SAP module crashing on login",
            "description": "SAP FI module crashes immediately after user login. Error code 'SYSTEM_FAILURE'. Multiple users affected in finance department.",
            "expected": "Should escalate - SAP",
        },
        {
            "summary": "Network connectivity issues in entire building",
            "description": "All users in building 3 cannot connect to network. Switches appear to be offline. Multiple departments affected.",
            "expected": "Should escalate - Comunicaciones",
        },
        {
            "summary": "Server not responding - production environment",
            "description": "Production application server PROD-APP-01 is not responding to ping. Services are down. High priority issue.",
            "expected": "Should escalate - Servidores",
        },
        {
            "summary": "Minor typo in help documentation",
            "description": "Found a small typo in the help section. Says 'recieve' instead of 'receive'.",
            "expected": "Should NOT escalate",
        },
        {
            "summary": "Request password reset",
            "description": "User forgot password and needs reset for email account.",
            "expected": "Should NOT escalate",
        },
    ]

    results = []
    for i, case in enumerate(test_cases, 1):
        print(f"\n{'-' * 80}")
        print(f"Test {i}: {case['summary']}")
        print(f"Expected: {case['expected']}")
        print(f"{'-' * 80}")

        result = system.analyze_ticket(
            summary=case['summary'],
            description=case['description'],
            include_reasoning=False,
        )

        print(f"Priority:   {result.priority}")
        print(f"Escalation: {result.escalation}")

        if result.escalation.top_k_teams:
            print(f"\nTop 3 teams:")
            for team in result.escalation.top_k_teams[:3]:
                print(f"  {team['label']:<20s} {team['p']:.1%}")

        # Track results
        results.append({
            "summary": case['summary'],
            "expected": case['expected'],
            "should_escalate": result.escalation.should_escalate,
            "team": result.escalation.escalate_to_team,
            "confidence": result.escalation.confidence,
        })

    return results


def main():
    print("=" * 80)
    print("ESCALATION MODEL COMPARISON")
    print("=" * 80)

    # Find models
    base_dir = Path("results/escalation_predictor")
    runs = sorted(base_dir.glob("run_*"), key=lambda p: p.name)

    if len(runs) < 2:
        print("\nNeed at least 2 model runs to compare.")
        print(f"Found: {[r.name for r in runs]}")
        return

    # Get old (second to last) and new (latest)
    old_model = runs[-2]
    new_model = runs[-1]

    print(f"\nOld Model: {old_model.name}")
    print(f"New Model: {new_model.name}")

    # Test both
    old_results = test_model(old_model, "OLD MODEL (biased data)")
    new_results = test_model(new_model, "NEW MODEL (balanced data)")

    # Compare
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    print(f"\n{'Case':<50s} {'Old':<20s} {'New':<20s} {'Better?':<10s}")
    print("-" * 100)

    for i, (old, new) in enumerate(zip(old_results, new_results)):
        old_decision = "ESCALATE" if old['should_escalate'] else "NO ESCALATION"
        new_decision = "ESCALATE" if new['should_escalate'] else "NO ESCALATION"

        # Simple heuristic: cases 1-4 should escalate, 5-6 should not
        correct_old = (i < 4 and old['should_escalate']) or (i >= 4 and not old['should_escalate'])
        correct_new = (i < 4 and new['should_escalate']) or (i >= 4 and not new['should_escalate'])

        better = "✓" if correct_new and not correct_old else ("=" if correct_new == correct_old else "✗")

        summary = old['summary'][:47] + "..." if len(old['summary']) > 50 else old['summary']
        print(f"{summary:<50s} {old_decision:<20s} {new_decision:<20s} {better:<10s}")

    print("\n" + "=" * 80)
    print("KEY IMPROVEMENTS")
    print("=" * 80)

    old_escalate_count = sum(1 for r in old_results if r['should_escalate'])
    new_escalate_count = sum(1 for r in new_results if r['should_escalate'])

    print(f"\nOld model: Escalated {old_escalate_count}/6 cases")
    print(f"New model: Escalated {new_escalate_count}/6 cases")
    print(f"\nExpected: Cases 1-4 should escalate (4 total)")
    print(f"Expected: Cases 5-6 should NOT escalate (2 total)")

    # Count correct decisions
    old_correct = sum(
        1 for i, r in enumerate(old_results)
        if (i < 4 and r['should_escalate']) or (i >= 4 and not r['should_escalate'])
    )
    new_correct = sum(
        1 for i, r in enumerate(new_results)
        if (i < 4 and r['should_escalate']) or (i >= 4 and not r['should_escalate'])
    )

    print(f"\nOld model accuracy: {old_correct}/6 ({old_correct/6*100:.0f}%)")
    print(f"New model accuracy: {new_correct}/6 ({new_correct/6*100:.0f}%)")

    if new_correct > old_correct:
        print(f"\n✓ NEW MODEL IS BETTER! (+{new_correct - old_correct} correct decisions)")
    elif new_correct == old_correct:
        print(f"\n= Models perform equally on these test cases")
    else:
        print(f"\n✗ Old model was better on these specific cases")


if __name__ == "__main__":
    main()
