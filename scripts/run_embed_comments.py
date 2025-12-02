"""
Run Comment Embeddings Script

Usage:
    python scripts/run_embed_comments.py --config config/embed_comments.yaml
"""

from pathlib import Path
import argparse
import logging
import sys

from src.pipeline import embed_comments
from src.utils.config import load_yaml_config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Embed comment body_clean texts."
    )
    parser.add_argument(
        "--config",
        default="config/embed_comments.yaml",
        help="Path to the YAML config.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg = load_yaml_config(Path(args.config))

    cfg = embed_comments.EmbedConfig(
        run_name=raw_cfg["run_name"],
        paths=raw_cfg["paths"],
        model=raw_cfg["model"],
        seed=raw_cfg["seed"],
        logging=raw_cfg["logging"],
    )

    embed_comments.run(cfg)


if __name__ == "__main__":
    main()
