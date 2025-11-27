from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import logging
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


@dataclass
class EmbedConfig:
    run_name: str
    paths: dict
    model: dict
    seed: int
    logging: dict


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def run(cfg: EmbedConfig) -> None:
    logging.basicConfig(
        level=cfg.logging.get("level", "INFO"),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    input_path = _resolve(cfg.paths["input_csv"])
    df = pd.read_csv(input_path, usecols=["id", "key", "full_narrative"])
    texts = df["full_narrative"].fillna("").tolist()
    total = len(texts)
    log.info("Loaded %s narratives from %s", f"{total:,}", input_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Loading %s on %s", cfg.model["name_or_path"], device)
    model = SentenceTransformer(cfg.model["name_or_path"], device=device)
    model.max_seq_length = cfg.model["max_seq_len"]
    dim = model.get_sentence_embedding_dimension()

    embeddings = np.zeros((total, dim), dtype=np.float32)
    batch_size = cfg.model["batch_size"]

    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        emb = model.encode(
            batch,
            batch_size=batch_size,
            normalize_embeddings=cfg.model.get("normalize_embeddings", True),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embeddings[start : start + len(emb)] = emb
        if start and start % (batch_size * 50) == 0:
            log.info("Encoded %s / %s texts", f"{start:,}", f"{total:,}")

    output_emb = _resolve(cfg.paths["embeddings_npy"])
    output_meta = _resolve(cfg.paths["metadata_json"])
    output_emb.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_emb, embeddings)
    log.info("Saved embeddings → %s", output_emb)

    metadata = {
        "run_name": cfg.run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": cfg.model["name_or_path"],
        "model_dim": dim,
        "num_records": total,
        "batch_size": batch_size,
        "max_seq_len": cfg.model["max_seq_len"],
        "seed": cfg.seed,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    metadata_path = output_meta
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    log.info("Saved metadata → %s", metadata_path)
