from pathlib import Path
import argparse

from src.pipeline import deduplication
from src.utils.config import DedupConfig, load_yaml_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run ticket-level deduplication.")
    parser.add_argument(
        "--config",
        default="config/dedup_tickets.yaml",
        help="Path to ticket dedup configuration.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = DedupConfig(**load_yaml_config(Path(args.config)))
    deduplication.run(cfg)


if __name__ == "__main__":
    main()

