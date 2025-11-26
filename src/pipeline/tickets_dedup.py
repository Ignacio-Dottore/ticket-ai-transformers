from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import faiss
from src.utils.config import DedupConfig

def _get_device(cfg: DedupConfig) -> str:
    """Choose device for embedding model; independent from FAISS GPU setting."""
    if cfg.model.get("force_cpu", False):
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

def load_tickets(cfg: DedupConfig) -> pd.DataFrame:
    print(f"[tickets_dedup] Loading tickets from {cfg.paths['input_csv']}...")
    df = pd.read_csv(cfg.paths["input_csv"], low_memory=False)
    print(f"[tickets_dedup] Loaded {len(df):,} tickets.")
    missing = set(cfg.columns["text_inputs"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df

def build_document_text(df: pd.DataFrame, cfg: DedupConfig) -> pd.DataFrame:
    text_cols = cfg.columns["text_inputs"]
    print("[tickets_dedup] Building document_text column...")
    df = df.copy()
    df[text_cols] = df[text_cols].fillna("")
    if "description" in text_cols:
        df["description"] = df["description"].replace(
            r"^\s*$", cfg.cleaning["empty_description_fill"], regex=True
        )
    df["document_text"] = (
        df[text_cols].agg(" ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return df

def load_model(cfg: DedupConfig):
    device = _get_device(cfg)
    print(f"[tickets_dedup] Loading model on {device}...")
    model = SentenceTransformer(cfg.model["name_or_path"])
    model.max_seq_length = cfg.model["max_seq_len"]
    model = model.to(device)
    if cfg.model.get("use_fp16", False) and device == "cuda":
        model = model.half()
        print("[tickets_dedup] Using FP16 for embeddings.")
    return model, device

def encode_text(df, model, cfg, device):
    print(
        f"[tickets_dedup] Encoding {len(df):,} tickets "
        f"(batch_size={cfg.model['batch_size']}, device={device})..."
    )
    embeddings = model.encode(
        df["document_text"].tolist(),
        batch_size=cfg.model["batch_size"],
        convert_to_tensor=False,
        show_progress_bar=True,
        normalize_embeddings=cfg.model["normalize"],
        device=device,
    )
    print(
        f"[tickets_dedup] Finished embedding. Shape={len(embeddings)}x"
        f"{embeddings[0].shape[0] if len(embeddings) else 0}."
    )
    return np.asarray(embeddings, dtype="float32")

def build_index(embeddings, cfg):
    d = embeddings.shape[1]
    print("[tickets_dedup] Building FAISS index (inner product)...")
    index = faiss.IndexFlatIP(d)
    if cfg.faiss.get("use_gpu") and torch.cuda.is_available():
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        except Exception as exc:
            print(f"Could not initialize FAISS GPU index, falling back to CPU: {exc}")
    index.add(embeddings)
    return index

def search_index(index, embeddings, cfg):
    top_k = cfg.faiss["top_k"]
    batch_size = cfg.faiss.get("search_batch_size", 0) or 0
    if batch_size <= 0:
        return index.search(embeddings, top_k)
    dist_parts = []
    idx_parts = []
    for start in range(0, len(embeddings), batch_size):
        end = min(start + batch_size, len(embeddings))
        dist, idx = index.search(embeddings[start:end], top_k)
        dist_parts.append(dist)
        idx_parts.append(idx)
    return np.vstack(dist_parts), np.vstack(idx_parts)

def find_duplicates(df, embeddings, cfg):
    index = build_index(embeddings, cfg)
    print("[tickets_dedup] Searching nearest neighbors...")
    distances, indices = search_index(index, embeddings, cfg)
    to_remove = set()
    for i in range(len(df)):
        for rank in range(1, cfg.faiss["top_k"]):
            j = indices[i][rank]
            if distances[i][rank] >= cfg.faiss["threshold"]:
                if len(df.iloc[i]["document_text"]) >= len(df.iloc[j]["document_text"]):
                    to_remove.add(j)
                else:
                    to_remove.add(i)
    to_remove = sorted(to_remove)
    return df.drop(index=to_remove), df.iloc[to_remove]

def save_outputs(clean_df, dup_df, cfg):
    print("[tickets_dedup] Saving outputs...")
    clean_df.to_csv(cfg.paths["output_clean"], index=False)
    dup_df.to_csv(cfg.paths["output_removed"], index=False)

def run(cfg: DedupConfig):
    tickets = load_tickets(cfg)
    tickets = build_document_text(tickets, cfg)
    model, device = load_model(cfg)
    embeddings = encode_text(tickets, model, cfg, device)

    # Let FAISS use multiple CPU threads where applicable
    if cfg.model.get("faiss_threads"):
        try:
            faiss.omp_set_num_threads(cfg.model["faiss_threads"])
            print(f"[tickets_dedup] FAISS threads set to {cfg.model['faiss_threads']}.")
        except Exception as exc:
            print(f"[tickets_dedup] Could not set FAISS threads: {exc}")

    clean_df, dup_df = find_duplicates(tickets, embeddings, cfg)
    save_outputs(clean_df, dup_df, cfg)
    print(f"[tickets_dedup] Removed {len(dup_df):,} duplicates; remaining {len(clean_df):,}.")
