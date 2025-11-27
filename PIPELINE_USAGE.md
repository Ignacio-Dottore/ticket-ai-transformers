# Data Cleaning Pipeline Usage

This document describes how to run the data cleaning pipeline from raw data to embeddings.

## Pipeline Overview

The pipeline consists of these steps:

1. **Clean Tickets** - Clean and standardize raw tickets data
2. **Deduplicate Tickets** - Remove duplicate tickets using semantic similarity
3. **Clean Comments** - Clean and standardize raw comments data
4. **Deduplicate Comments** - Remove duplicate comments per-ticket using semantic similarity
5. **Prepare Narratives** - Aggregate comments and create full_narrative column
6. **Embed Tickets** - Create embeddings for the full_narrative column

## Running the Pipeline

### Step 1: Clean Tickets

```bash
python scripts/run_tickets_cleaning.py --config config/tickets_cleaning.yaml
```

**Output:** `data/tickets_clean.csv`

### Step 2: Deduplicate Tickets

```bash
python scripts/run_tickets_dedup.py --config config/dedup_tickets.yaml
```

**Outputs:**
- `results/dedup/tickets_clean_deduped.csv` (clean tickets)
- `results/dedup/tickets_clean_duplicates_removed.csv` (removed duplicates)

### Step 3: Clean Comments

```bash
python scripts/run_comments_cleaning.py --config config/comments_cleaning.yaml
```

**Output:** `data/comments_clean.csv`

### Step 4: Deduplicate Comments

```bash
python scripts/run_comments_dedup.py --config config/dedup_comments.yaml
```

**Outputs:**
- `results/comments_clean_deduped_fast_parallel.csv` (clean comments)
- `results/comments_removed_fast_parallel.csv` (removed duplicates)

### Step 5: Prepare Full Narratives

```bash
python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml
```

**Outputs:**
- `results/tickets_full_narratives.csv` (6 columns: id, key, summary, description, all_comments, full_narrative)
- `results/tickets_hybrid_final.csv` (all metadata columns + narratives)

### Step 6: Embed Tickets

```bash
python scripts/run_embed_tickets.py --config config/embed_tickets.yaml
```

**Outputs:**
- `results/ticket_embeddings.npy` (numpy array of embeddings)
- `results/ticket_metadata.json` (embedding metadata)

## Configuration Files

All configuration files are in the `config/` directory:

- `config/tickets_cleaning.yaml` - Tickets cleaning configuration
- `config/dedup_tickets.yaml` - Tickets deduplication configuration
- `config/comments_cleaning.yaml` - Comments cleaning configuration
- `config/dedup_comments.yaml` - Comments deduplication configuration
- `config/prepare_narratives.yaml` - Narrative preparation configuration
- `config/embed_tickets.yaml` - Embedding configuration

## Quick Start (If you already have deduped data)

If you already have `tickets_clean_deduped.csv` and `comments_clean_deduped_fast_parallel.csv`:

```bash
# Step 5: Prepare narratives
python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml

# Step 6: Create embeddings
python scripts/run_embed_tickets.py --config config/embed_tickets.yaml
```

## Directory Structure

```
TicketAI/
├── config/                          # Configuration files
│   ├── tickets_cleaning.yaml
│   ├── dedup_tickets.yaml
│   ├── comments_cleaning.yaml
│   ├── dedup_comments.yaml
│   ├── prepare_narratives.yaml     # NEW
│   └── embed_tickets.yaml
├── data/                            # Intermediate data
│   ├── raw/
│   │   ├── tickets.csv
│   │   └── comments.csv
│   ├── tickets_clean.csv
│   └── comments_clean.csv
├── results/                         # Final outputs
│   ├── dedup/
│   │   ├── tickets_clean_deduped.csv
│   │   └── tickets_clean_duplicates_removed.csv
│   ├── comments_clean_deduped_fast_parallel.csv
│   ├── comments_removed_fast_parallel.csv
│   ├── tickets_full_narratives.csv  # Ready for embedding
│   ├── tickets_hybrid_final.csv     # With all metadata
│   ├── ticket_embeddings.npy
│   └── ticket_metadata.json
├── scripts/                         # Run scripts
│   ├── run_tickets_cleaning.py
│   ├── run_tickets_dedup.py
│   ├── run_comments_cleaning.py
│   ├── run_comments_dedup.py
│   ├── run_prepare_narratives.py    # NEW
│   └── run_embed_tickets.py
└── src/
    └── pipeline/                    # Pipeline modules
        ├── tickets_cleaning.py
        ├── tickets_dedup.py
        ├── comments_cleaning.py
        ├── comments_dedup.py
        ├── prepare_narratives.py    # NEW
        └── embed_tickets.py
```

## Notes

- All scripts follow a config-driven pattern
- Each step can be run independently if the required input files exist
- Configurations can be modified to change paths, parameters, etc.
- The prepare_narratives step replicates the exact logic from `notebooks/1_data_cleaning.ipynb`
