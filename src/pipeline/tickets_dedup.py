from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import faiss
from src.utils.config import DedupConfig

def load_tickets(cfg: DedupConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.paths["input_csv"], low_memory=False)
    missing = set(cfg.columns["text_inputs"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df

def build_document_text(df: pd.DataFrame, cfg: DedupConfig) -> pd.DataFrame:
    text_cols = cfg.columns["text_inputs"]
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
    model = SentenceTransformer(cfg.model["name_or_path"])
    model.max_seq_length = cfg.model["max_seq_len"]
    device = "cuda" if cfg.faiss["use_gpu"] and torch.cuda.is_available() else "cpu"
    return model.to(device), device

def encode_text(df, model, cfg, device):
    embeddings = model.encode(
        df["document_text"].tolist(),
        batch_size=cfg.model["batch_size"],
        convert_to_tensor=False,
        show_progress_bar=True,
        normalize_embeddings=cfg.model["normalize"],
        device=device,
    )
    return np.asarray(embeddings, dtype="float32")

def build_index(embeddings, cfg):
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    if cfg.faiss["use_gpu"] and torch.cuda.is_available():
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(embeddings)
    return index

def find_duplicates(df, embeddings, cfg):
    index = build_index(embeddings, cfg)
    distances, indices = index.search(embeddings, cfg.faiss["top_k"])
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
    clean_df.to_csv(cfg.paths["output_clean"], index=False)
    dup_df.to_csv(cfg.paths["output_removed"], index=False)

def run(cfg: DedupConfig):
    tickets = load_tickets(cfg)
    tickets = build_document_text(tickets, cfg)
    model, device = load_model(cfg)
    embeddings = encode_text(tickets, model, cfg, device)
    clean_df, dup_df = find_duplicates(tickets, embeddings, cfg)
    save_outputs(clean_df, dup_df, cfg)
    print(f"Removed {len(dup_df):,} duplicates; remaining {len(clean_df):,}.")
