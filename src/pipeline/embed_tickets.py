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
    # Default to small batches on CPU to reduce RAM spikes
    return min(default_bs, 4)


def _maybe_quantize_cpu_model(model: SentenceTransformer, log: logging.Logger) -> SentenceTransformer:
    """
    Optionally apply dynamic int8 quantization on CPU to cut memory.
    Enabled via EMBED_CPU_QUANTIZE=1.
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
    except Exception as exc:  # pragma: no cover - best-effort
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

            # Already on CPU with batch_size=1 -> re-raise
            raise


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def run(cfg: EmbedConfig) -> None:
    # Logging setup
    logging.basicConfig(
        level=cfg.logging.get("level", "INFO"),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)

    # Config validation
    required_keys = ["input_csv", "embeddings_npy", "records_metadata_csv", "run_metadata_json"]
    for key in required_keys:
        if key not in cfg.paths:
            raise KeyError(f"Missing required config key: paths.{key}")

    # Reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # First, check for checkpoint to determine what we need to load
    input_path = _resolve(cfg.paths["input_csv"])
    checkpoint_path = _resolve(cfg.paths["embeddings_npy"]).with_suffix('.checkpoint.npy')
    batch_size = cfg.model["batch_size"]

    start_from = 0
    embeddings = None

    # Get total count first (use pandas to handle multi-line fields correctly)
    log.info("Counting total records...")
    total = len(pd.read_csv(input_path, usecols=["id"]))
    log.info("Total records: %s", f"{total:,}")

    checkpoint_exists = False
    if checkpoint_path.exists():
        log.info("Found checkpoint at %s, resuming...", checkpoint_path)
        checkpoint_exists = True
        embeddings_temp = np.load(checkpoint_path, mmap_mode='r')
        total = embeddings_temp.shape[0]  # Get actual total from checkpoint
        log.info("Total records from checkpoint: %s", f"{total:,}")

        # Find last non-zero row to resume from
        # Check in chunks to save memory
        chunk_size = 10000
        start_from = 0
        for i in range(0, total, chunk_size):
            chunk = embeddings_temp[i:min(i+chunk_size, total)]
            non_zero_in_chunk = np.any(chunk != 0, axis=1)
            if non_zero_in_chunk.any():
                start_from = i + np.where(non_zero_in_chunk)[0][-1] + 1

        # Round down to batch boundary
        start_from = (start_from // batch_size) * batch_size
        log.info("Resuming from index %s / %s", f"{start_from:,}", f"{total:,}")

        # Close the checkpoint file to free memory before loading model
        del embeddings_temp
        embeddings = None

    # Load only the data we need - use chunking for memory efficiency
    log.info("Loading narratives from %s", input_path)
    if start_from > 0:
        # Only load remaining texts using chunking
        texts_remaining = []
        chunksize = 1000
        for chunk in pd.read_csv(input_path, usecols=["full_narrative"],
                                 skiprows=range(1, start_from + 1),
                                 chunksize=chunksize):
            texts_remaining.extend(chunk["full_narrative"].fillna("").tolist())
        log.info("Loaded %s remaining narratives (skipped %s already processed)",
                 f"{len(texts_remaining):,}", f"{start_from:,}")
    else:
        # Load all data using chunking
        texts_remaining = []
        chunksize = 1000
        for chunk in pd.read_csv(input_path, usecols=["full_narrative"],
                                 chunksize=chunksize):
            texts_remaining.extend(chunk["full_narrative"].fillna("").tolist())
        log.info("Loaded %s narratives from %s", f"{total:,}", input_path)

    # Free memory
    import gc
    gc.collect()

    # Load model (allow forcing CPU via env var)
    force_cpu = os.environ.get("EMBED_FORCE_CPU", "").lower() in {"1", "true", "yes", "cpu"}
    device = "cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading model %s on %s", cfg.model["name_or_path"], device)

    model = _load_model_from_cfg(cfg, device, log)
    dim = model.get_sentence_embedding_dimension()

    # Prepare output embedding array
    if checkpoint_exists:
        # For resume: memory-map the checkpoint file to avoid loading it all into RAM
        log.info("Opening checkpoint file in r+ mode...")
        embeddings = np.load(checkpoint_path, mmap_mode='r+')
    else:
        # Fresh run: use normal array with checkpointing
        log.info("Creating new embedding array...")
        embeddings = np.zeros((total, dim), dtype=np.float32)

    # Encode remaining texts
    num_remaining = len(texts_remaining)
    current_device = device
    current_batch_size = batch_size
    if current_device == "cpu":
        current_batch_size = _cpu_batch_override(current_batch_size)
    current_model = model
    if num_remaining > 0:
        log.info("Encoding %s remaining texts...", f"{num_remaining:,}")
        i = 0
        while i < num_remaining:
            batch_texts = texts_remaining[i:min(i + current_batch_size, num_remaining)]

            # Calculate the actual index in the full embeddings array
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

            # Log progress and save checkpoint periodically (every ~50 batches of the current size)
            if (i // max(used_bs, 1)) % 50 == 0 and not checkpoint_exists:  # Checkpointing only for fresh runs
                log.info(
                    "Encoded %s / %s texts (batch_size=%s, device=%s)",
                    f"{embedding_start_idx + len(emb):,}",
                    f"{total:,}",
                    used_bs,
                    current_device,
                )
                np.save(checkpoint_path, embeddings)

            # Advance by the actual encoded count
            i += len(emb)
            current_batch_size = used_bs

        # After resuming, we need to flush the changes to the mmaped file
        if checkpoint_exists and hasattr(embeddings, 'flush'):
            log.info("Flushing changes to checkpoint file...")
            embeddings.flush()

    log.info("Encoding complete: %s texts", f"{total:,}")

    # Save final embeddings - this will resolve the mmap
    output_emb = _resolve(cfg.paths["embeddings_npy"])
    output_emb.parent.mkdir(parents=True, exist_ok=True)
    log.info("Saving final embeddings to %s...", output_emb)
    np.save(output_emb, embeddings)
    log.info("Saved embeddings → %s", output_emb)

    # Remove checkpoint file after successful completion
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        log.info("Removed checkpoint file")

    # Save per-ticket metadata (id + key) - reload full metadata only
    records_path = _resolve(cfg.paths["records_metadata_csv"])
    records_path.parent.mkdir(parents=True, exist_ok=True)
    df_meta = pd.read_csv(input_path, usecols=["id", "key"])
    df_meta.to_csv(records_path, index=False)
    log.info("Saved per-ticket metadata → %s", records_path)

    # Safe device string
    device_info = current_device if current_device == "cpu" else torch.cuda.get_device_name(0)

    # Save run metadata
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
