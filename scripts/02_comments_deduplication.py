"""
FAST parallel semantic deduplication of comments per ticket using:
    - multilingual-e5-base embeddings (ONE global embedding pass)
    - FAISS cosine similarity per ticket
    - KEEP LATEST COMMENT (by created_comment)
    - If timestamps equal → KEEP LONGEST body
    - Parallel per-ticket dedup using threads (shared embeddings)

Key optimizations vs previous version:
--------------------------------------
1. ONE global embedding pass on GPU (as before).
2. Pre-group ticket indices once (no df.index[...] scan in the loop).
3. Per-ticket dedup runs in parallel threads (joblib, backend='threading'):
   - no extra embeddings copies
   - reasonable CPU utilization
4. Timestamps are normalized: parsed with utc=True then made tz-naive
   to avoid tz-aware vs tz-naive comparison errors.
"""

import os
import numpy as np
import pandas as pd
import torch
import faiss
from joblib import Parallel, delayed
from sentence_transformers import SentenceTransformer


# ---------------- CONFIG ----------------
THRESHOLD = 0.95
TOP_K = 5

MAX_SEQ_LEN = 256        # you chose this
BATCH_SIZE = 128         # adjust down if you hit GPU OOM

INPUT_PATH   = "../data/comments_clean.csv"
OUTPUT_PATH  = "../results/comments_clean_deduped_fast_parallel.csv"
REMOVED_PATH = "../results/comments_removed_fast_parallel.csv"

# Number of worker threads for per-ticket dedup
N_JOBS = min(4, os.cpu_count() or 2)   # be conservative on WSL2


# ---------------- LOAD DATA ----------------
print("* Loading comments...")
df = pd.read_csv(INPUT_PATH, low_memory=False)
print(f"Loaded {len(df):,} comments.")

required = ["comment_id", "ticket_id", "body", "created_comment"]
for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Normalize index so we can safely use integer positions
df = df.reset_index(drop=True)

# Text cleaning
df["body"] = df["body"].fillna("").astype(str).str.strip()

# ---- Timestamp normalization (IMPORTANT) ----
# 1) Parse with utc=True to avoid FutureWarning about mixed time zones
# 2) Remove timezone to get uniform tz-naive datetime64[ns]
df["created_comment"] = pd.to_datetime(df["created_comment"], errors="coerce", utc=True)
df["created_comment"] = df["created_comment"].dt.tz_localize(None)

# Treat NaT as "very old" so any valid timestamp wins
df["created_comment"] = df["created_comment"].fillna(pd.Timestamp.min)


# ---------------- LOAD MODEL ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"* Using device: {device}")

model = SentenceTransformer("/home/dotto/projects/TicketAI/models/e5-base")
model.max_seq_length = MAX_SEQ_LEN
model = model.to(device)
model = model.half()  # FP16 for speed / lower VRAM


# ---------------- GLOBAL EMBEDDING PASS ----------------
print("* Encoding ALL comments once...")

all_texts = df["body"].tolist()

embeddings = model.encode(
    all_texts,
    batch_size=BATCH_SIZE,
    convert_to_tensor=False,
    show_progress_bar=True,
    normalize_embeddings=True,
    device=device,
)

embeddings = np.asarray(embeddings).astype("float32")
n, d = embeddings.shape
print(f"* Got embeddings for {n:,} comments with dimension {d}.")


# ---------------- PRE-GROUP TICKETS (KEY OPTIMIZATION) ----------------
print("* Pre-grouping ticket indices...")
# Dictionary: ticket_id → ndarray of row indices
ticket_groups = {
    ticket_id: df.index[df["ticket_id"] == ticket_id].to_numpy()
    for ticket_id in df["ticket_id"].unique()
}
ticket_ids = list(ticket_groups.keys())
num_tickets = len(ticket_ids)
print(f"* Found {num_tickets:,} tickets.")


# ---------------- PER-TICKET DEDUP USING PRECOMPUTED EMBEDDINGS ----------------
def dedupe_ticket(ticket_id):
    """
    Deduplicate comments inside a ticket, using precomputed embeddings.

    Strategy:
        1. Use embeddings[idx_array] as local vectors.
        2. KEEP LATEST COMMENT (by created_comment).
        3. If timestamps are equal → KEEP LONGEST body.

    Returns:
        kept_global:   np.ndarray of global indices to keep
        removed_global: np.ndarray of global indices to drop
    """
    idx_array = ticket_groups[ticket_id]

    # 0 or 1 comment → nothing to dedup
    if len(idx_array) <= 1:
        return idx_array, np.array([], dtype=int)

    # Local views
    local_embs = embeddings[idx_array]  # shape: (m, d)
    m = local_embs.shape[0]

    # Build FAISS index for this ticket
    index = faiss.IndexFlatIP(d)
    index.add(local_embs)

    distances, neighbors = index.search(local_embs, TOP_K)

    created_times = df.loc[idx_array, "created_comment"].to_numpy()
    body_lengths = df.loc[idx_array, "body"].str.len().to_numpy()

    to_remove_local = set()

    for i in range(m):
        if i in to_remove_local:
            continue

        for rank in range(1, TOP_K):  # skip self at rank 0
            j = neighbors[i, rank]
            sim = distances[i, rank]

            if sim < THRESHOLD:
                continue

            # Compare timestamps first: KEEP LATEST
            if created_times[i] != created_times[j]:
                if created_times[i] >= created_times[j]:
                    # i is later → remove j
                    to_remove_local.add(j)
                else:
                    # j is later → remove i
                    to_remove_local.add(i)
                    break
            else:
                # Same timestamp → KEEP LONGEST
                if body_lengths[i] >= body_lengths[j]:
                    to_remove_local.add(j)
                else:
                    to_remove_local.add(i)
                    break

    if not to_remove_local:
        return idx_array, np.array([], dtype=int)

    to_remove_local = np.array(sorted(to_remove_local), dtype=int)

    # Map local indices back to global indices
    removed_global = idx_array[to_remove_local]
    mask = np.ones(m, dtype=bool)
    mask[to_remove_local] = False
    kept_global = idx_array[mask]

    return kept_global, removed_global


# Wrapper to track progress in main thread
def process_chunk(chunk_ticket_ids, chunk_idx, total_chunks):
    kept_list = []
    removed_list = []

    for k, ticket_id in enumerate(chunk_ticket_ids, start=1):
        kept, removed = dedupe_ticket(ticket_id)
        kept_list.append(kept)
        removed_list.append(removed)

    print(f"  Finished chunk {chunk_idx+1}/{total_chunks} "
          f"({len(chunk_ticket_ids)} tickets).")

    return kept_list, removed_list


print(f"* Running parallel per-ticket deduplication with {N_JOBS} threads...")

# ---- Chunk ticket_ids to control scheduling and progress logging ----
CHUNK_SIZE = 2000
chunks = [
    ticket_ids[i : i + CHUNK_SIZE]
    for i in range(0, num_tickets, CHUNK_SIZE)
]
num_chunks = len(chunks)

results = Parallel(n_jobs=N_JOBS, backend="threading")(
    delayed(process_chunk)(chunk, ci, num_chunks)
    for ci, chunk in enumerate(chunks)
)

# Aggregate results
all_kept = []
all_removed = []

for kept_list, removed_list in results:
    for arr in kept_list:
        if arr.size > 0:
            all_kept.append(arr)
    for arr in removed_list:
        if arr.size > 0:
            all_removed.append(arr)

all_kept = np.concatenate(all_kept) if all_kept else np.array([], dtype=int)
all_removed = np.concatenate(all_removed) if all_removed else np.array([], dtype=int)

# In case of overlaps or inconsistencies, ensure no index is both kept and removed
removed_set = set(all_removed.tolist())
all_kept = np.array([idx for idx in all_kept if idx not in removed_set], dtype=int)

print(f"* Removed {len(all_removed):,} near-duplicate comments.")
print(f"* Remaining {len(all_kept):,} comments.")


# ---------------- SAVE RESULTS ----------------
df_clean = df.iloc[all_kept].copy()
df_removed = df.iloc[all_removed].copy()

df_clean.to_csv(OUTPUT_PATH, index=False)
df_removed.to_csv(REMOVED_PATH, index=False)

print("\n* Saved FAST parallel per-ticket deduplicated comments.")
print(f"  Clean file   → {OUTPUT_PATH}")
print(f"  Removed file → {REMOVED_PATH}")
