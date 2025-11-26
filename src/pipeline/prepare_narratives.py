"""
Prepare Full Narratives + Comment Embeddings Pipeline

This module:
✔ Aggregates deduplicated comments with deduplicated tickets
✔ Creates ticket-level narrative (summary + description + all comments)
✔ Produces comment-level dataset for embeddings
✔ Outputs:
    - tickets_full_narratives.csv
    - tickets_comments_clean_for_embeddings.csv
    - tickets_hybrid_final.csv
"""

from dataclasses import dataclass
from pathlib import Path
import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)


# =====================================================================
# CONFIG
# =====================================================================

@dataclass
class PrepareNarrativesConfig:
    """Configuration for narrative preparation pipeline."""
    tickets_deduped: Path                # input: deduped tickets CSV
    comments_deduped: Path               # input: deduped comments CSV
    output_narratives: Path              # output: tickets_full_narratives.csv
    output_hybrid: Path                  # output: tickets_hybrid_final.csv
    output_comments_for_embeddings: Path # output: tickets_comments_clean_for_embeddings.csv


# =====================================================================
# NORMALIZATION UTILITIES
# =====================================================================

def normalize_text(text):
    """Normalize text by removing excess whitespace."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = text.replace('\n', ' ').replace('\r', '').replace('\t', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def clean_text(text):
    """Final cleaning for full_narrative."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def run(cfg: PrepareNarrativesConfig) -> None:
    logger.info("=" * 80)
    logger.info("PREPARING FULL NARRATIVES + COMMENT EMBEDDINGS DATASETS")
    logger.info("=" * 80)

    # -------------------------------------------------------------
    # Load deduplicated tickets
    # -------------------------------------------------------------
    logger.info(f"Loading deduplicated tickets → {cfg.tickets_deduped}")
    tickets = pd.read_csv(cfg.tickets_deduped, low_memory=False)
    logger.info(f"Loaded {len(tickets):,} tickets")

    # -------------------------------------------------------------
    # Load deduplicated comments
    # -------------------------------------------------------------
    logger.info(f"Loading deduplicated comments → {cfg.comments_deduped}")
    comments = pd.read_csv(cfg.comments_deduped, low_memory=False)
    logger.info(f"Loaded {len(comments):,} comments")

    # -------------------------------------------------------------
    # Normalize comment bodies
    # -------------------------------------------------------------
    logger.info("Normalizing comment bodies…")
    comments["body_clean"] = comments["body"].apply(normalize_text)

    # -------------------------------------------------------------
    # Sort comments chronologically
    # -------------------------------------------------------------
    logger.info("Sorting comments by ticket_id + created_comment…")
    comments = comments.sort_values(["ticket_id", "created_comment"])

    # -------------------------------------------------------------
    # Build the comment-level dataset for embeddings
    # -------------------------------------------------------------
    logger.info("Preparing comment-level dataset for embeddings…")
    comments_for_embeddings = comments[[
        "comment_id",
        "ticket_id",
        "body_clean",
        "author_name",
        "author_key",
        "created_comment",
        "updated_comment"
    ]]

    out_comments = cfg.output_comments_for_embeddings
    out_comments.parent.mkdir(parents=True, exist_ok=True)
    comments_for_embeddings.to_csv(out_comments, index=False)
    logger.info(f"Saved comment embedding dataset → {out_comments}")

    # -------------------------------------------------------------
    # Group comments into tickets (for full_narrative)
    # -------------------------------------------------------------
    logger.info("Aggregating comments per ticket…")
    comments_grouped = (
        comments
        .groupby("ticket_id")["body_clean"]
        .apply(lambda x: "\n".join(x))
        .reset_index()
        .rename(columns={"ticket_id": "id", "body_clean": "all_comments"})
    )

    logger.info(f"Created {len(comments_grouped):,} aggregated comment groups")

    # -------------------------------------------------------------
    # Merge tickets with aggregated comments
    # -------------------------------------------------------------
    logger.info("Merging tickets with comment groups…")
    tickets_hybrid = tickets.merge(comments_grouped, on="id", how="left")
    tickets_hybrid["all_comments"] = tickets_hybrid["all_comments"].fillna("")

    # -------------------------------------------------------------
    # Build ticket-level full_narrative
    # -------------------------------------------------------------
    logger.info("Creating full_narrative…")
    tickets_hybrid["full_narrative"] = (
        tickets_hybrid["summary"].fillna("") + "\n" +
        tickets_hybrid["description"].fillna("") + "\n" +
        tickets_hybrid["all_comments"].fillna("")
    )

    tickets_hybrid["full_narrative"] = tickets_hybrid["full_narrative"].apply(clean_text)

    # -------------------------------------------------------------
    # Save tickets_hybrid_final.csv (contains all metadata)
    # -------------------------------------------------------------
    out_hybrid = cfg.output_hybrid
    out_hybrid.parent.mkdir(parents=True, exist_ok=True)
    tickets_hybrid.to_csv(out_hybrid, index=False)
    logger.info(f"Saved complete hybrid dataset → {out_hybrid}")

    # -------------------------------------------------------------
    # Save tickets_full_narratives.csv (ONLY columns needed for embedding)
    # -------------------------------------------------------------
    out_narratives = cfg.output_narratives
    out_narratives.parent.mkdir(parents=True, exist_ok=True)

    tickets_narratives = tickets_hybrid[[
        "id",
        "key",
        "summary",
        "description",
        "all_comments",
        "full_narrative"
    ]]

    tickets_narratives.to_csv(out_narratives, index=False)
    logger.info(f"Saved ticket embedding dataset → {out_narratives}")

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total tickets: {len(tickets_hybrid):,}")
    logger.info(f"Tickets with comments: {(tickets_hybrid['all_comments'] != '').sum():,}")
    logger.info(f"Tickets without comments: {(tickets_hybrid['all_comments'] == '').sum():,}")
    logger.info(f"Avg full_narrative length: {tickets_hybrid['full_narrative'].str.len().mean():.0f}")
    logger.info(f"Max full_narrative length: {tickets_hybrid['full_narrative'].str.len().max():,}")
    logger.info(f"Output files:")
    logger.info(f"  - {out_narratives}")
    logger.info(f"  - {out_comments}")
    logger.info(f"  - {out_hybrid}")
    logger.info("=" * 80)
