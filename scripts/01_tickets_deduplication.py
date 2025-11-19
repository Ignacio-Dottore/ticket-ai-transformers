"""
Semantic deduplication script for long texts using:
    - intfloat/multilingual-e5-base (multilingual semantic embedding model)
    - FAISS (fast nearest-neighbor search for large datasets)

Supports:
    ✓ Ticket-level deduplication (long text)
    ✓ Exact inner-product (cosine) FAISS search
    ✓ GPU acceleration if available

Outputs:
    - CLEAN dataset
    - REMOVED duplicates
"""
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import faiss

# ---- Paths -------------------------------------------------------------
INPUT_PATH   = "../data/tickets_clean.csv"
OUTPUT_PATH  = "../results/tickets_clean_deduped.csv"
REMOVED_PATH = "../results/tickets_clean_duplicates_removed.csv"

# ---- Settings for long ticket narratives -------------------------------
THRESHOLD = 0.99   # cosine similarity threshold for duplicates
BATCH_SIZE = 32   # reduce batch; tickets are long
TOP_K      = 5     # neighbors to check for duplicates
MAX_SEQ_LEN = 512     # faster + avoids OOM

# ---- Load data ---------------------------------------------------------
print("* Loading tickets...")
df = pd.read_csv(INPUT_PATH, low_memory=False)
print(f"Loaded {len(df):,} tickets.")

# ---- Build document_text -----------------------------------------------
text_cols = ["summary", "description"]

print("* Building document_text from selected columns...")

df[text_cols] = df[text_cols].fillna("")
df["description"] = df["description"].replace(
    r"^\s*$", "Sin descripcion adicional.", regex=True
)

df["document_text"] = (
    df[text_cols]
    .agg(" ".join, axis=1)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

n = len(df)

# ---- Load model --------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"* Using device: {device}")

model = SentenceTransformer("/home/dotto/projects/TicketAI/models/e5-base")
model.max_seq_length = MAX_SEQ_LEN
model = model.to(device)   # <- THIS LINE FORCES GPU

# ---- Encode texts ------------------------------------------------------
print("* Encoding ticket narratives with multilingual-e5-base...")
embeddings = model.encode(
    df["document_text"].tolist(),
    batch_size=BATCH_SIZE,
    convert_to_tensor=False,         # FAISS requires numpy arrays
    show_progress_bar=True,
    normalize_embeddings=True,
    device=device,
)

embeddings = np.asarray(embeddings).astype("float32")
d = embeddings.shape[1]  # embedding dimension

# ---- Build FAISS index -------------------------------------------------
print("* Building FAISS index (inner product)...")

index = faiss.IndexFlatIP(d)  # exact cosine similarity (with normalized vectors)

if torch.cuda.is_available():
    print("* Moving FAISS index to GPU...")
    res = faiss.StandardGpuResources()
    # index = faiss.index_cpu_to_gpu(res, 0, index)

index.add(embeddings)
print(f" Added {n:,} vectors to index.")

# ---- Query FAISS neighbors ---------------------------------------------
print("* Searching nearest neighbors...")
distances, indices = index.search(embeddings, TOP_K)

# ---- Semantic deduplication --------------------------------------------
print(f"* Deduplicating with threshold={THRESHOLD}...")

to_remove = set()

for i in range(n):
    for rank in range(1, TOP_K):   # skip rank 0 (the item itself)
        j = indices[i][rank]
        sim = distances[i][rank]

        if sim >= THRESHOLD:
            # keep the longer narrative
            if len(df.iloc[i]["document_text"]) >= len(df.iloc[j]["document_text"]):
                to_remove.add(j)
            else:
                to_remove.add(i)

to_remove = sorted(to_remove)
removed_df = df.iloc[to_remove]
df_clean   = df.drop(index=to_remove)

# ---- Save results -------------------------------------------------------
print(f"\* Removed {len(to_remove):,} near-duplicate tickets.")
print(f"Remaining: {len(df_clean):,}")

removed_df.to_csv(REMOVED_PATH, index=False)
df_clean.to_csv(OUTPUT_PATH, index=False)

print("\n* Saved deduplicated tickets.")  