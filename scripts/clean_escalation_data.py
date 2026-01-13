#!/usr/bin/env python3
"""
Clean Escalation Data - Remove Biased Labels

Problem: 81% of tickets are marked "not_escalated", but this is unreliable because:
- People forget to escalate
- Unassigned tickets default to "not_escalated"
- Tickets that took 3+ days are marked "not_escalated" (suspicious)

Solution: Keep all escalated tickets, but filter "not_escalated" to only reliable cases.

Usage:
    python scripts/clean_escalation_data.py \
        --input results/tickets_hybrid_final.csv \
        --output results/tickets_escalation_balanced.csv
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path


def clean_escalation_data(
    input_csv: Path,
    output_csv: Path,
    max_resolution_hours: float = 100,
    min_not_escalated_ratio: float = 0.3,
) -> None:
    """
    Clean escalation data by filtering unreliable "not_escalated" labels.

    Args:
        input_csv: Input CSV file path
        output_csv: Output CSV file path
        max_resolution_hours: Max resolution time for reliable "not_escalated" (default: 100h)
        min_not_escalated_ratio: Minimum ratio of not_escalated to keep (default: 0.3)
    """
    print("=" * 80)
    print("CLEANING ESCALATION DATA")
    print("=" * 80)

    # Load data
    print(f"\n1. Loading data from {input_csv}...")
    df = pd.read_csv(input_csv, low_memory=False)
    print(f"   Total tickets: {len(df):,}")

    # Calculate resolution time
    print("\n2. Calculating resolution time...")
    df['created'] = pd.to_datetime(df['created'], errors='coerce')
    df['resolved'] = pd.to_datetime(df['resolved'], errors='coerce')
    df['resolution_time_hours'] = (df['resolved'] - df['created']).dt.total_seconds() / 3600

    # Original distribution
    print("\n3. Original distribution:")
    escalated = df[df['escalate_to_name'] != 'not escalated']
    not_escalated = df[df['escalate_to_name'] == 'not escalated']
    print(f"   Escalated:     {len(escalated):,} ({len(escalated)/len(df)*100:.1f}%)")
    print(f"   Not escalated: {len(not_escalated):,} ({len(not_escalated)/len(df)*100:.1f}%)")

    # Analyze "not_escalated" quality
    print("\n4. Analyzing 'not_escalated' quality:")
    unassigned = (not_escalated['assignee_name'] == 'unassigned').sum()
    print(f"   Unassigned: {unassigned:,} ({unassigned/len(not_escalated)*100:.1f}%)")

    slow_resolution = (not_escalated['resolution_time_hours'] > max_resolution_hours).sum()
    print(f"   Slow resolution (>{max_resolution_hours}h): {slow_resolution:,} ({slow_resolution/len(not_escalated)*100:.1f}%)")

    not_done = (not_escalated['status_name'] != 'done').sum()
    print(f"   Not completed: {not_done:,} ({not_done/len(not_escalated)*100:.1f}%)")

    # Filter: Keep all escalated
    print("\n5. Filtering data...")
    print("   Keeping ALL escalated tickets...")
    df_escalated = escalated.copy()

    # Filter: Keep only reliable "not_escalated"
    print("   Filtering 'not_escalated' to keep only reliable cases:")
    print("     - Must be assigned (not unassigned)")
    print("     - Must be completed (status = done)")
    print(f"     - Must be resolved quickly (<{max_resolution_hours}h)")

    df_not_escalated_reliable = not_escalated[
        (not_escalated['assignee_name'] != 'unassigned') &
        (not_escalated['status_name'] == 'done') &
        (not_escalated['resolution_time_hours'] < max_resolution_hours) &
        (not_escalated['resolution_time_hours'].notna())
    ].copy()

    print(f"   Reliable 'not_escalated': {len(df_not_escalated_reliable):,}")

    # Check if we have enough not_escalated samples
    target_not_escalated = int(len(df_escalated) / min_not_escalated_ratio)

    if len(df_not_escalated_reliable) < target_not_escalated:
        print(f"\n   Warning: Only {len(df_not_escalated_reliable):,} reliable 'not_escalated' found.")
        print(f"   Target was {target_not_escalated:,} for {min_not_escalated_ratio:.0%} ratio.")
        print(f"   Relaxing filters to get more samples...")

        # Relax: Remove resolution time constraint
        df_not_escalated_reliable = not_escalated[
            (not_escalated['assignee_name'] != 'unassigned') &
            (not_escalated['status_name'] == 'done')
        ].copy()

        print(f"   After relaxing: {len(df_not_escalated_reliable):,} samples")

        # If still not enough, sample what we have
        if len(df_not_escalated_reliable) < len(df_escalated):
            print(f"   Still fewer than escalated samples. Using all available.")

    # Sample to balance if we have too many
    if len(df_not_escalated_reliable) > len(df_escalated) * 3:
        # Don't let not_escalated dominate too much
        n_sample = int(len(df_escalated) * 2.5)
        print(f"   Sampling {n_sample:,} from {len(df_not_escalated_reliable):,} to prevent imbalance")
        df_not_escalated_reliable = df_not_escalated_reliable.sample(n=n_sample, random_state=42)

    # Combine
    df_clean = pd.concat([df_escalated, df_not_escalated_reliable])
    df_clean = df_clean.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

    # Final distribution
    print("\n6. Final distribution:")
    escalated_final = df_clean[df_clean['escalate_to_name'] != 'not escalated']
    not_escalated_final = df_clean[df_clean['escalate_to_name'] == 'not escalated']
    print(f"   Escalated:     {len(escalated_final):,} ({len(escalated_final)/len(df_clean)*100:.1f}%)")
    print(f"   Not escalated: {len(not_escalated_final):,} ({len(not_escalated_final)/len(df_clean)*100:.1f}%)")
    print(f"   Total:         {len(df_clean):,} (from {len(df):,}, kept {len(df_clean)/len(df)*100:.1f}%)")

    # Show team distribution
    print("\n7. Top escalation teams in cleaned data:")
    team_counts = df_clean[df_clean['escalate_to_name'] != 'not escalated']['escalate_to_name'].value_counts()
    for team, count in team_counts.head(10).items():
        print(f"   {team:<30s}: {count:,}")

    # Quality metrics
    print("\n8. Quality improvements:")
    print(f"   Avg resolution time (escalated): {escalated_final['resolution_time_hours'].median():.1f}h")
    print(f"   Avg resolution time (not_esc):   {not_escalated_final['resolution_time_hours'].median():.1f}h")

    unassigned_final = (not_escalated_final['assignee_name'] == 'unassigned').sum()
    print(f"   Unassigned in not_escalated: {unassigned_final:,} ({unassigned_final/len(not_escalated_final)*100:.1f}%)")

    # Save
    print(f"\n9. Saving cleaned data to {output_csv}...")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_csv, index=False)
    print(f"   ✓ Saved {len(df_clean):,} tickets")

    print("\n" + "=" * 80)
    print("✓ CLEANING COMPLETE")
    print("=" * 80)
    print(f"\nNext step: Retrain the escalation model:")
    print(f"  PYTHONPATH=. python scripts/escalation_predictor.py train \\")
    print(f"    --input-csv {output_csv} \\")
    print(f"    --text-cols summary description \\")
    print(f"    --label-col escalate_to_key \\")
    print(f"    --output-dir results/escalation_predictor")


def main():
    parser = argparse.ArgumentParser(
        description="Clean escalation data by filtering unreliable labels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tickets_hybrid_final.csv"),
        help="Input CSV file (default: results/tickets_hybrid_final.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tickets_escalation_balanced.csv"),
        help="Output CSV file (default: results/tickets_escalation_balanced.csv)",
    )
    parser.add_argument(
        "--max-resolution-hours",
        type=float,
        default=100,
        help="Max resolution time for reliable 'not_escalated' tickets (default: 100)",
    )
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.3,
        help="Minimum ratio of not_escalated to keep (default: 0.3 = 30%%)",
    )

    args = parser.parse_args()

    clean_escalation_data(
        input_csv=args.input,
        output_csv=args.output,
        max_resolution_hours=args.max_resolution_hours,
        min_not_escalated_ratio=args.min_ratio,
    )


if __name__ == "__main__":
    main()
