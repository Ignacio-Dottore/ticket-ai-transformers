"""
Run Prepare Narratives Script

Usage:
    python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml
"""

from pathlib import Path
import argparse
import logging
import sys

from src.pipeline import prepare_narratives
from src.utils.config import load_yaml_config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare full narratives and comment embeddings dataset."
    )
    parser.add_argument(
        "--config",
        default="config/prepare_narratives.yaml",
        help="Path to the YAML config.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg = load_yaml_config(Path(args.config))

    cfg = prepare_narratives.PrepareNarrativesConfig(
        tickets_deduped=Path(raw_cfg["paths"]["tickets_deduped"]),
        comments_deduped=Path(raw_cfg["paths"]["comments_deduped"]),
        output_narratives=Path(raw_cfg["paths"]["output_narratives"]),
        output_hybrid=Path(raw_cfg["paths"]["output_hybrid"]),
        output_comments_for_embeddings=Path(raw_cfg["paths"]["output_comments_for_embeddings"]),
    )

    prepare_narratives.run(cfg)


if __name__ == "__main__":
    main()
