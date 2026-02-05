import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

try:  # torch 2.1+ prefers torch.ao.quantization
    from torch.ao.quantization import quantize_dynamic
except Exception:  # pragma: no cover
    try:
        from torch.quantization import quantize_dynamic  # type: ignore
    except Exception:
        quantize_dynamic = None


# ======================================================================
# CONFIG
# ======================================================================

@dataclass
class EmbedConfig:
    run_name: str
    paths: dict
    model: dict
    seed: int
    logging: dict


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _cpu_batch_override(default_bs: int) -> int:
    """Optional env override for CPU batch size to keep memory low."""
    override = os.environ.get("EMBED_CPU_MAX_BATCH", "")
    if override:
        try:
            return max(1, min(default_bs, int(override)))
        except ValueError:
            pass
    return min(default_bs, 4)


def _maybe_quantize_cpu_model(model: SentenceTransformer, log: logging.Logger) -> SentenceTransformer:
    """
    Optionally apply dynamic int8 quantization on CPU to cut memory.
    Enable with EMBED_CPU_QUANTIZE=1.
    """
    if quantize_dynamic is None:
        return model

    should_quant = os.environ.get("EMBED_CPU_QUANTIZE", "").lower() in {"1", "true", "yes", "on"}
    if not should_quant:
        return model

    try:
        transformer = model._first_module().auto_model  # type: ignore[attr-defined]
        quantized = quantize_dynamic(transformer, {torch.nn.Linear}, dtype=torch.qint8)
        model._first_module().auto_model = quantized  # type: ignore[attr-defined]
        log.info("Applied dynamic int8 quantization on CPU to reduce memory.")
    except Exception as exc:  # pragma: no cover
        log.warning("CPU quantization failed; continuing without it: %s", exc)
    return model


def _load_model_from_cfg(cfg: "EmbedConfig", device: str, log: logging.Logger) -> SentenceTransformer:
    model = SentenceTransformer(cfg.model["name_or_path"], device=device)
    model.max_seq_length = cfg.model["max_seq_len"]
    if device == "cpu":
        model = _maybe_quantize_cpu_model(model, log)
    return model


def _encode_with_backoff(
    model: SentenceTransformer,
    device: str,
    texts: list[str],
    batch_size: int,
    cfg: "EmbedConfig",
    log: logging.Logger,
) -> tuple[np.ndarray, int, SentenceTransformer, str]:
    """
    Encode texts, halving batch size on OOM and falling back to CPU if GPU cannot
    handle even batch_size=1. Returns embeddings, the batch size used, the model
    (reloaded if we switched devices), and the device used.
    """
    bs = batch_size
    current_model = model
    current_device = device

    while True:
        try:
            emb = current_model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=cfg.model.get("normalize_embeddings", True),
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return emb, bs, current_model, current_device
        except RuntimeError as exc:
            message = str(exc).lower()
            is_oom = "out of memory" in message or "cuda out of memory" in message
            if not is_oom:
                raise

            log.warning("OOM at batch_size=%s on %s; reducing batch...", bs, current_device)
            if current_device == "cuda":
                torch.cuda.empty_cache()

            if bs > 1:
                bs = max(1, bs // 2)
                continue

            if current_device == "cuda":
                log.warning("Switching to CPU for remaining batches...")
                current_device = "cpu"
                current_model = _load_model_from_cfg(cfg, current_device, log)
                bs = 1
                continue

            raise


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def run(cfg: EmbedConfig) -> None:
    logging.basicConfig(
        level=cfg.logging.get("level", "INFO"),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)

    required_keys = ["input_csv", "embeddings_npy", "records_metadata_csv", "run_metadata_json"]
    for key in required_keys:
        if key not in cfg.paths:
            raise KeyError(f"Missing required config key: paths.{key}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    input_path = _resolve(cfg.paths["input_csv"])
    checkpoint_path = _resolve(cfg.paths["embeddings_npy"]).with_suffix(".checkpoint.npy")
    batch_size = cfg.model["batch_size"]

    start_from = 0
    embeddings = None

    log.info("Counting total records...")
    total = len(pd.read_csv(input_path, usecols=["comment_id"]))
    log.info("Total records: %s", f"{total:,}")

    checkpoint_exists = False
    if checkpoint_path.exists():
        log.info("Found checkpoint at %s, resuming...", checkpoint_path)
        checkpoint_exists = True
        embeddings_temp = np.load(checkpoint_path, mmap_mode="r")
        total = embeddings_temp.shape[0]
        log.info("Total records from checkpoint: %s", f"{total:,}")

        chunk_size = 10000
        start_from = 0
        for i in range(0, total, chunk_size):
            chunk = embeddings_temp[i:min(i + chunk_size, total)]
            non_zero_in_chunk = np.any(chunk != 0, axis=1)
            if non_zero_in_chunk.any():
                start_from = i + np.where(non_zero_in_chunk)[0][-1] + 1

        start_from = (start_from // batch_size) * batch_size
        log.info("Resuming from index %s / %s", f"{start_from:,}", f"{total:,}")

        del embeddings_temp
        embeddings = None

    log.info("Loading comment texts from %s", input_path)
    texts_remaining: list[str] = []
    chunksize = 1000
    usecols_text = ["body_clean"]
    if start_from > 0:
        for chunk in pd.read_csv(
            input_path,
            usecols=usecols_text,
            skiprows=range(1, start_from + 1),
            chunksize=chunksize,
        ):
            texts_remaining.extend(chunk["body_clean"].fillna("").tolist())
        log.info(
            "Loaded %s remaining comments (skipped %s already processed)",
            f"{len(texts_remaining):,}",
            f"{start_from:,}",
        )
    else:
        for chunk in pd.read_csv(input_path, usecols=usecols_text, chunksize=chunksize):
            texts_remaining.extend(chunk["body_clean"].fillna("").tolist())
        log.info("Loaded %s comments from %s", f"{total:,}", input_path)

    import gc
    gc.collect()

    force_cpu = os.environ.get("EMBED_FORCE_CPU", "").lower() in {"1", "true", "yes", "cpu"}
    device = "cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading model %s on %s", cfg.model["name_or_path"], device)

    model = _load_model_from_cfg(cfg, device, log)
    dim = model.get_sentence_embedding_dimension()

    if checkpoint_exists:
        log.info("Loading checkpoint into memory (no mmap to avoid WSL2 I/O bottleneck)...")
        embeddings = np.load(checkpoint_path)  # Load into RAM instead of mmap
    else:
        log.info("Creating new embedding array in memory...")
        embeddings = np.zeros((total, dim), dtype=np.float32)

    num_remaining = len(texts_remaining)
    current_device = device
    current_batch_size = batch_size
    if current_device == "cpu":
        current_batch_size = _cpu_batch_override(current_batch_size)
    current_model = model
    if num_remaining > 0:
        log.info("Encoding %s remaining comments...", f"{num_remaining:,}")
        i = 0
        while i < num_remaining:
            batch_texts = texts_remaining[i:min(i + current_batch_size, num_remaining)]

            embedding_start_idx = start_from + i

            emb, used_bs, current_model, current_device = _encode_with_backoff(
                current_model,
                current_device,
                batch_texts,
                current_batch_size,
                cfg,
                log,
            )

            embeddings[embedding_start_idx : embedding_start_idx + len(emb)] = emb

            # Log progress every 50 batches
            if (i // max(used_bs, 1)) % 50 == 0:
                log.info(
                    "Encoded %s / %s comments (batch_size=%s, device=%s)",
                    f"{embedding_start_idx + len(emb):,}",
                    f"{total:,}",
                    used_bs,
                    current_device,
                )

            # Save checkpoint to disk less frequently (in-memory array, so this is fast)
            if (i // max(used_bs, 1)) % 1000 == 0:
                np.save(checkpoint_path, embeddings)

            i += len(emb)
            current_batch_size = used_bs

        log.info("Saving final checkpoint...")
        np.save(checkpoint_path, embeddings)

    log.info("Encoding complete: %s comments", f"{total:,}")

    output_emb = _resolve(cfg.paths["embeddings_npy"])
    output_emb.parent.mkdir(parents=True, exist_ok=True)
    log.info("Saving final embeddings to %s...", output_emb)
    np.save(output_emb, embeddings)
    log.info("Saved embeddings → %s", output_emb)

    if checkpoint_path.exists():
        checkpoint_path.unlink()
        log.info("Removed checkpoint file")

    records_path = _resolve(cfg.paths["records_metadata_csv"])
    records_path.parent.mkdir(parents=True, exist_ok=True)
    meta_cols = ["comment_id", "ticket_id", "author_name", "author_key", "created_comment", "updated_comment"]
    df_meta = pd.read_csv(input_path, usecols=meta_cols)
    df_meta.to_csv(records_path, index=False)
    log.info("Saved per-comment metadata → %s", records_path)

    device_info = current_device if current_device == "cpu" else torch.cuda.get_device_name(0)

    output_run_meta = _resolve(cfg.paths["run_metadata_json"])
    run_metadata = {
        "run_name": cfg.run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": cfg.model["name_or_path"],
        "model_dim": dim,
        "num_records": total,
        "batch_size": current_batch_size,
        "max_seq_len": cfg.model["max_seq_len"],
        "normalize_embeddings": cfg.model.get("normalize_embeddings", True),
        "seed": cfg.seed,
        "device": device_info,
        "source_file": str(input_path),
    }
    with open(output_run_meta, "w", encoding="utf-8") as fh:
        json.dump(run_metadata, fh, indent=2)

    log.info("DONE.")
    