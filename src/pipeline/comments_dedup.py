from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sentence_transformers import SentenceTransformer


@dataclass
class CommentDedupConfig:
    run_name: str
    paths: Dict[str, str]
    model: Dict[str, object]
    faiss: Dict[str, object]
    columns: Dict[str, str]
    parallel: Dict[str, int]
    cleaning: Dict[str, object]

    @classmethod
    def from_dict(cls, data: Dict) -> "CommentDedupConfig":
        return cls(
            run_name=data["run_name"],
            paths=data["paths"],
            model=data["model"],
            faiss=data["faiss"],
            columns=data["columns"],
            parallel=data["parallel"],
            cleaning=data["cleaning"],
        )


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_comments(cfg: CommentDedupConfig) -> pd.DataFrame:
    df = pd.read_csv(_resolve(cfg.paths["input_csv"]), low_memory=False)
    required = [
        cfg.columns["comment_id"],
        cfg.columns["ticket_id"],
        cfg.columns["body"],
        cfg.columns["timestamp"],
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df.reset_index(drop=True)


def normalize_text_and_time(df: pd.DataFrame, cfg: CommentDedupConfig) -> pd.DataFrame:
    body_col = cfg.columns["body"]
    ts_col = cfg.columns["timestamp"]
    df = df.copy()
    df[body_col] = (
        df[body_col]
        .fillna(cfg.cleaning.get("empty_body_fill", ""))
        .astype(str)
        .str.strip()
    )

    df[ts_col] = pd.to_datetime(
        df[ts_col], errors="coerce", utc=True
    ).dt.tz_localize(None)

    fill_strategy = cfg.cleaning.get("timestamp_fill", "min")
    if fill_strategy == "min":
        df[ts_col] = df[ts_col].fillna(pd.Timestamp.min)
    elif fill_strategy == "max":
        df[ts_col] = df[ts_col].fillna(pd.Timestamp.max)
    else:
        df[ts_col] = df[ts_col].fillna(pd.to_datetime(fill_strategy))

    return df


def load_model(cfg: CommentDedupConfig) -> Tuple[SentenceTransformer, str]:
    device = (
        "cuda"
        if torch.cuda.is_available() and cfg.model.get("force_cpu", False) is False
        else "cpu"
    )
    model = SentenceTransformer(cfg.model["name_or_path"])
    model.max_seq_length = cfg.model["max_seq_len"]
    model = model.to(device)
    if cfg.model.get("use_fp16", False) and device == "cuda":
        model = model.half()
    return model, device


def encode_bodies(
    df: pd.DataFrame, model: SentenceTransformer, device: str, cfg: CommentDedupConfig
) -> np.ndarray:
    body_col = cfg.columns["body"]
    embeddings = model.encode(
        df[body_col].tolist(),
        batch_size=cfg.model["batch_size"],
        convert_to_tensor=False,
        show_progress_bar=True,
        normalize_embeddings=cfg.model.get("normalize", True),
        device=device,
    )
    return np.asarray(embeddings, dtype="float32")


def build_ticket_groups(
    df: pd.DataFrame, cfg: CommentDedupConfig
) -> Dict[int, np.ndarray]:
    ticket_col = cfg.columns["ticket_id"]
    return {
        ticket_id: df.index[df[ticket_col] == ticket_id].to_numpy()
        for ticket_id in df[ticket_col].unique()
    }


def _dedupe_single_ticket(
    ticket_id: int,
    idx_array: np.ndarray,
    embeddings: np.ndarray,
    df: pd.DataFrame,
    cfg: CommentDedupConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(idx_array) <= 1:
        return idx_array, np.array([], dtype=int)

    top_k = cfg.faiss["top_k"]
    threshold = cfg.faiss["threshold"]
    body_col = cfg.columns["body"]
    ts_col = cfg.columns["timestamp"]

    local_embs = embeddings[idx_array]
    d = local_embs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(local_embs)

    distances, neighbors = index.search(local_embs, top_k)
    ts = df.loc[idx_array, ts_col].to_numpy()
    lengths = df.loc[idx_array, body_col].str.len().to_numpy()

    to_remove = set()

    for i in range(len(idx_array)):
        if i in to_remove:
            continue
        for rank in range(1, top_k):
            j = neighbors[i, rank]
            if distances[i, rank] < threshold:
                continue
            if ts[i] != ts[j]:
                if ts[i] >= ts[j]:
                    to_remove.add(j)
                else:
                    to_remove.add(i)
                    break
            else:
                if lengths[i] >= lengths[j]:
                    to_remove.add(j)
                else:
                    to_remove.add(i)
                    break

    if not to_remove:
        return idx_array, np.array([], dtype=int)

    to_remove = np.array(sorted(to_remove), dtype=int)
    mask = np.ones(len(idx_array), dtype=bool)
    mask[to_remove] = False
    kept = idx_array[mask]
    removed = idx_array[to_remove]
    return kept, removed


def dedupe_comments(
    df: pd.DataFrame, embeddings: np.ndarray, cfg: CommentDedupConfig
) -> Tuple[np.ndarray, np.ndarray]:
    ticket_groups = build_ticket_groups(df, cfg)
    ticket_ids = list(ticket_groups.keys())

    n_jobs = cfg.parallel.get("n_jobs", 1)
    chunk_size = cfg.parallel.get("chunk_size", 1000)

    chunks: List[List[int]] = [
        ticket_ids[i : i + chunk_size] for i in range(0, len(ticket_ids), chunk_size)
    ]

    def process_chunk(chunk: List[int]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        kept_arrays: List[np.ndarray] = []
        removed_arrays: List[np.ndarray] = []
        for t_id in chunk:
            keep, remove = _dedupe_single_ticket(
                t_id, ticket_groups[t_id], embeddings, df, cfg
            )
            if keep.size:
                kept_arrays.append(keep)
            if remove.size:
                removed_arrays.append(remove)
        return kept_arrays, removed_arrays

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(process_chunk)(chunk) for chunk in chunks
    )

    kept_indices: List[np.ndarray] = []
    removed_indices: List[np.ndarray] = []

    for kept_arrs, removed_arrs in results:
        kept_indices.extend(kept_arrs)
        removed_indices.extend(removed_arrs)

    kept = np.concatenate(kept_indices) if kept_indices else np.array([], dtype=int)
    removed = (
        np.concatenate(removed_indices) if removed_indices else np.array([], dtype=int)
    )

    removed_set = set(removed.tolist())
    kept = np.array([idx for idx in kept if idx not in removed_set], dtype=int)

    return kept, removed


def save_outputs(
    df: pd.DataFrame,
    kept_idx: np.ndarray,
    removed_idx: np.ndarray,
    cfg: CommentDedupConfig,
) -> None:
    output_dir = _resolve(cfg.paths.get("output_dir", "results/dedup"))
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = output_dir / Path(cfg.paths["output_clean"]).name
    removed_path = output_dir / Path(cfg.paths["output_removed"]).name

    df.iloc[kept_idx].to_csv(clean_path, index=False)
    df.iloc[removed_idx].to_csv(removed_path, index=False)
    print(
        f"[comment_dedup] Removed {len(removed_idx):,} comments, kept {len(kept_idx):,}.\n"
        f"  Clean   → {clean_path}\n"
        f"  Removed → {removed_path}"
    )


def run(cfg: CommentDedupConfig) -> None:
    df = load_comments(cfg)
    df = normalize_text_and_time(df, cfg)
    model, device = load_model(cfg)
    embeddings = encode_bodies(df, model, device, cfg)
    kept, removed = dedupe_comments(df, embeddings, cfg)
    save_outputs(df, kept, removed, cfg)
