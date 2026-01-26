#!/usr/bin/env python3
"""
Demo Data Setup Script

Sets up TicketAI with demo data for testing and evaluation.
This script processes demo tickets and comments, generates embeddings,
and builds the hybrid search indexes.

Usage:
    python scripts/setup_demo.py [--skip-embeddings] [--cpu-only]

Options:
    --skip-embeddings    Skip embedding generation (use pre-computed if available)
    --cpu-only          Force CPU for embedding generation
    --quick             Skip anonymization for faster setup
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.vector_index import VectorIndex, IndexConfig
from src.retrieval.sparse_index import SparseIndex, BM25Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DEMO_DATA_DIR = PROJECT_ROOT / "examples" / "demo_data"
RESULTS_DIR = PROJECT_ROOT / "examples" / "demo_results"
NARRATIVES_DIR = RESULTS_DIR / "narratives"
EMBEDDINGS_DIR = RESULTS_DIR / "embeddings"
INDEXES_DIR = RESULTS_DIR / "indexes"
DEDUP_DIR = RESULTS_DIR / "dedup"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Set up TicketAI with demo data for testing."
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip embedding generation (use existing if available)",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU for embedding generation",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick setup without anonymization",
    )
    return parser.parse_args()


def ensure_directories():
    """Create necessary output directories."""
    for dir_path in [NARRATIVES_DIR, EMBEDDINGS_DIR, INDEXES_DIR, DEDUP_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    logger.info("✓ Output directories created")


def prepare_demo_tickets():
    """Load and prepare demo tickets for the pipeline."""
    logger.info("=" * 70)
    logger.info("STEP 1: Preparing demo tickets")
    logger.info("=" * 70)

    # Load demo tickets
    tickets_path = DEMO_DATA_DIR / "tickets_demo.csv"
    if not tickets_path.exists():
        raise FileNotFoundError(f"Demo tickets not found: {tickets_path}")

    tickets = pd.read_csv(tickets_path)
    logger.info(f"Loaded {len(tickets):,} demo tickets")

    # Save as "deduplicated" tickets (demo data is already clean)
    dedup_path = DEDUP_DIR / "tickets_clean_deduped.csv"
    tickets.to_csv(dedup_path, index=False)
    logger.info(f"Saved tickets → {dedup_path}")

    return tickets


def prepare_demo_comments():
    """Load and prepare demo comments for the pipeline."""
    logger.info("=" * 70)
    logger.info("STEP 2: Preparing demo comments")
    logger.info("=" * 70)

    # Load demo comments
    comments_path = DEMO_DATA_DIR / "comments_demo.csv"
    if not comments_path.exists():
        raise FileNotFoundError(f"Demo comments not found: {comments_path}")

    comments = pd.read_csv(comments_path)
    logger.info(f"Loaded {len(comments):,} demo comments")

    # Save as "deduplicated" comments
    dedup_path = DEDUP_DIR / "comments_clean_deduped.csv"
    comments.to_csv(dedup_path, index=False)
    logger.info(f"Saved comments → {dedup_path}")

    return comments


def prepare_narratives(tickets: pd.DataFrame, comments: pd.DataFrame, quick: bool = False):
    """Build narratives from tickets and comments."""
    logger.info("=" * 70)
    logger.info("STEP 3: Building narratives")
    logger.info("=" * 70)

    # Normalize text
    def normalize_text(text):
        if pd.isna(text) or not isinstance(text, str):
            return ""
        import re
        text = text.replace('\n', ' ').replace('\r', '').replace('\t', ' ')
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    # Clean comment bodies
    comments["body_clean"] = comments["body"].apply(normalize_text)

    # Aggregate comments per ticket
    logger.info("Aggregating comments per ticket...")
    comments_grouped = (
        comments
        .groupby("ticket_id")["body_clean"]
        .apply(lambda x: "\n".join(x))
        .reset_index()
        .rename(columns={"ticket_id": "id", "body_clean": "all_comments"})
    )

    # Merge tickets with comments
    tickets_hybrid = tickets.merge(comments_grouped, on="id", how="left")
    tickets_hybrid["all_comments"] = tickets_hybrid["all_comments"].fillna("")

    # Build full narrative
    tickets_hybrid["full_narrative"] = (
        tickets_hybrid["summary"].fillna("") + " " +
        tickets_hybrid["description"].fillna("") + " " +
        tickets_hybrid["all_comments"].fillna("")
    ).apply(normalize_text)

    # Add synthetic escalation labels for demo training if missing
    if "escalate_to_key" not in tickets_hybrid.columns:
        def _demo_escalation_label(row):
            try:
                ticket_id = int(row.get("id", 0))
            except Exception:
                ticket_id = int(row.name) + 1
            mod = ticket_id % 3
            if mod == 0:
                return "not_escalated"
            return "team_alpha" if mod == 1 else "team_beta"

        tickets_hybrid["escalate_to_key"] = tickets_hybrid.apply(
            _demo_escalation_label, axis=1
        )

    # Save narratives (columns needed for embedding)
    narratives_path = NARRATIVES_DIR / "tickets_narratives.csv"
    tickets_narratives = tickets_hybrid[[
        "id", "key", "summary", "description", "all_comments", "full_narrative"
    ]]
    tickets_narratives.to_csv(narratives_path, index=False)
    logger.info(f"Saved ticket narratives → {narratives_path}")

    # Save full hybrid dataset
    hybrid_path = RESULTS_DIR / "tickets_hybrid_final.csv"
    tickets_hybrid.to_csv(hybrid_path, index=False)
    logger.info(f"Saved hybrid dataset → {hybrid_path}")

    # Save comments for embedding
    comments_embed_path = NARRATIVES_DIR / "comments_narratives.csv"
    comments_for_embed = comments[[
        "comment_id", "ticket_id", "body_clean",
        "author_name", "author_key", "created_comment", "updated_comment"
    ]].copy()
    comments_for_embed.rename(columns={"body_clean": "body_clean"}, inplace=True)
    comments_for_embed.to_csv(comments_embed_path, index=False)
    logger.info(f"Saved comment narratives → {comments_embed_path}")

    return tickets_hybrid, comments


def generate_embeddings(narratives: pd.DataFrame, cpu_only: bool = False):
    """Generate embeddings for demo data."""
    logger.info("=" * 70)
    logger.info("STEP 4: Generating embeddings")
    logger.info("=" * 70)

    import os
    if cpu_only:
        os.environ["EMBED_FORCE_CPU"] = "1"

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
        raise

    # Check for local model first, then fall back to HuggingFace
    model_path = PROJECT_ROOT / "models" / "bge-m3"
    if model_path.exists():
        model_name = str(model_path)
        logger.info(f"Using local model: {model_name}")
    else:
        model_name = "BAAI/bge-m3"
        logger.info(f"Local model not found, downloading from HuggingFace: {model_name}")

    # Determine device
    device = "cpu" if cpu_only else ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading embedding model...")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = 512
    dim = model.get_sentence_embedding_dimension()
    logger.info(f"Model loaded. Embedding dimension: {dim}")

    # Generate ticket embeddings
    texts = narratives["full_narrative"].fillna("").tolist()
    logger.info(f"Generating embeddings for {len(texts)} tickets...")

    batch_size = 8 if device == "cpu" else 32
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    # Save embeddings
    embeddings_path = EMBEDDINGS_DIR / "ticket_embeddings.npy"
    np.save(embeddings_path, embeddings)
    logger.info(f"Saved embeddings → {embeddings_path}")

    # Save metadata
    metadata_path = EMBEDDINGS_DIR / "ticket_records_metadata.csv"
    metadata = narratives[["id", "key"]].copy()
    metadata.to_csv(metadata_path, index=False)
    logger.info(f"Saved metadata → {metadata_path}")

    return embeddings, dim


def build_indexes(embeddings: np.ndarray, narratives: pd.DataFrame, dim: int):
    """Build FAISS and BM25 indexes."""
    logger.info("=" * 70)
    logger.info("STEP 5: Building search indexes")
    logger.info("=" * 70)

    # Load text source for BM25
    narratives_path = NARRATIVES_DIR / "tickets_narratives.csv"
    text_df = pd.read_csv(narratives_path)

    # Prepare metadata
    metadata_path = EMBEDDINGS_DIR / "ticket_records_metadata.csv"
    metadata = pd.read_csv(metadata_path)
    metadata = metadata.merge(text_df[["id", "full_narrative"]], on="id", how="left")
    texts = metadata["full_narrative"].fillna("").tolist()

    # Build dense (FAISS) index
    logger.info("Building FAISS dense index...")
    dense_config = IndexConfig(
        index_type="hnsw",
        metric="ip",
        ef_search=64,
        ef_construction=40,
    )

    dense_index = VectorIndex(dimension=dim, config=dense_config)
    dense_index.build(
        embeddings=embeddings,
        metadata=metadata,
        source_type="tickets",
    )

    dense_index.save(
        index_path=INDEXES_DIR / "tickets_dense.index",
        metadata_path=INDEXES_DIR / "tickets_dense_metadata.parquet",
        config_path=INDEXES_DIR / "tickets_dense_config.json",
    )
    logger.info("✓ Dense index saved")

    # Build sparse (BM25) index
    logger.info("Building BM25 sparse index...")
    sparse_config = BM25Config(
        k1=1.5,
        b=0.75,
        tokenizer="simple",
    )

    sparse_index = SparseIndex(config=sparse_config)
    sparse_index.build(
        texts=texts,
        metadata=metadata,
        source_type="tickets",
    )

    sparse_index.save(
        index_path=INDEXES_DIR / "tickets_sparse.pkl",
        metadata_path=INDEXES_DIR / "tickets_sparse_metadata.parquet",
        config_path=INDEXES_DIR / "tickets_sparse_config.json",
    )
    logger.info("✓ Sparse index saved")


def check_existing_embeddings():
    """Check if embeddings already exist."""
    embeddings_path = EMBEDDINGS_DIR / "ticket_embeddings.npy"
    metadata_path = EMBEDDINGS_DIR / "ticket_records_metadata.csv"
    return embeddings_path.exists() and metadata_path.exists()


def load_existing_embeddings():
    """Load existing embeddings."""
    embeddings_path = EMBEDDINGS_DIR / "ticket_embeddings.npy"
    embeddings = np.load(embeddings_path)
    return embeddings, embeddings.shape[1]


def main():
    args = parse_args()

    logger.info("=" * 70)
    logger.info("TicketAI Demo Setup")
    logger.info("=" * 70)
    logger.info(f"Project root: {PROJECT_ROOT}")
    logger.info(f"Demo data dir: {DEMO_DATA_DIR}")
    logger.info("")

    # Check demo data exists
    if not (DEMO_DATA_DIR / "tickets_demo.csv").exists():
        logger.error(f"Demo data not found in {DEMO_DATA_DIR}")
        logger.error("Please ensure tickets_demo.csv and comments_demo.csv exist.")
        sys.exit(1)

    # Create directories
    ensure_directories()

    # Step 1-2: Prepare demo data
    tickets = prepare_demo_tickets()
    comments = prepare_demo_comments()

    # Step 3: Build narratives
    narratives, _ = prepare_narratives(tickets, comments, quick=args.quick)

    # Step 4: Generate embeddings
    if args.skip_embeddings and check_existing_embeddings():
        logger.info("Skipping embedding generation (using existing)")
        embeddings, dim = load_existing_embeddings()
    else:
        embeddings, dim = generate_embeddings(narratives, cpu_only=args.cpu_only)

    # Step 5: Build indexes
    build_indexes(embeddings, narratives, dim)

    # Summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("✓ DEMO SETUP COMPLETE!")
    logger.info("=" * 70)
    logger.info("")
    logger.info("You can now:")
    logger.info("  1. Start the API:")
    logger.info("     uvicorn src.api.main:app --reload --port 8001")
    logger.info("")
    logger.info("  2. Start the UI:")
    logger.info("     streamlit run src/ui/app.py --server.port 8501")
    logger.info("")
    logger.info("  3. Test with curl:")
    logger.info('     curl -X POST http://localhost:8001/triage/quick \\')
    logger.info('       -H "Content-Type: application/json" \\')
    logger.info('       -d \'{"summary": "Cannot login", "description": "500 error"}\'')
    logger.info("")
    logger.info("Demo data contains 60 realistic IT support tickets in english and spanish with comments.")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
