import os
import sys
import json
import logging
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


# ----------------------------------------------------
# LOGGING
# ----------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)


# ----------------------------------------------------
# CONFIG
# ----------------------------------------------------
MODEL_PATH = "/home/dotto/models/bge-m3"
INPUT_PATH = "../results/tickets_full_narratives.csv"
EMB_PATH   = "../results/ticket_embeddings.npy"
META_PATH  = "../results/ticket_metadata.json"

BATCH_SIZE = 64            # You may increase to 128 after testing
MAX_SEQ_LEN = 512
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ----------------------------------------------------
# GPU CHECK
# ----------------------------------------------------
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    gb = free / 1024**3
    log.info(f"GPU free memory: {gb:.2f} GB")

    if gb < 3:
        log.warning("Low GPU memory (<3 GB). Consider reducing BATCH_SIZE.")
else:
    log.warning("Running on CPU — very slow.")


# ----------------------------------------------------
# LOAD DATA (optimized)
# ----------------------------------------------------
if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

log.info("* Loading dataset (id, key, full_narrative)...")

# Load ONLY necessary columns
df = pd.read_csv(INPUT_PATH, usecols=["id", "key", "full_narrative"])
texts = df["full_narrative"].fillna("").tolist()

total = len(texts)
log.info(f"Loaded {total:,} narratives.")


# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model folder missing at: {MODEL_PATH}")

device = "cuda" if torch.cuda.is_available() else "cpu"
log.info(f"* Loading BGE-M3 on {device}...")

try:
    model = SentenceTransformer(MODEL_PATH, device=device)
except Exception as e:
    log.error("❌ Model failed to load.")
    raise e

model.max_seq_length = MAX_SEQ_LEN

D = model.get_sentence_embedding_dimension()


# ----------------------------------------------------
# PREALLOCATE EMBEDDINGS
# ----------------------------------------------------
log.info(f"* Preallocating embedding matrix: ({total}, {D})")
embeddings = np.zeros((total, D), dtype=np.float32)


# ----------------------------------------------------
# ENCODE LOOP (optimized)
# ----------------------------------------------------
log.info("* Encoding embeddings with BGE-M3...")

for i in range(0, total, BATCH_SIZE):
    batch_texts = texts[i : i + BATCH_SIZE]

    try:
        batch_emb = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )
    except RuntimeError as e:
        log.error(f"❌ RuntimeError at batch {i}. Possibly CUDA OOM.")
        raise e

    # Write batch directly into preallocated array
    embeddings[i : i + len(batch_emb)] = batch_emb

    if i % (50 * BATCH_SIZE) == 0:
        log.info(f"Encoded {i:,} / {total:,} texts...")


log.info(f"* Final embedding matrix: {embeddings.shape}")


# ----------------------------------------------------
# SAVE ARTIFACTS
# ----------------------------------------------------
np.save(EMB_PATH, embeddings)
log.info(f"Saved embeddings → {EMB_PATH}")

metadata = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "model_path": MODEL_PATH,
    "model_dim": D,
    "num_records": total,
    "batch_size": BATCH_SIZE,
    "max_seq_len": MAX_SEQ_LEN,
    "seed": SEED,
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "tickets": df[["id", "key"]].to_dict(orient="records")
}

with open(META_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

log.info(f"Saved metadata → {META_PATH}")
log.info("✓ Embedding pipeline completed successfully.")
