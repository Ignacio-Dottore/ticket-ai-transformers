"""
Run the documentation cleaning + anonymization pipeline.

Usage:
    python scripts/run_docs_cleaning.py --config config/docs_cleaning.yaml
"""

import argparse
from pathlib import Path
from src.pipeline.docs_cleaning import PrepareDocsStrictConfig, run
from src.utils.config import load_yaml_config


def parse_args():
    parser = argparse.ArgumentParser(description="Clean + anonymize documentation for embeddings.")
    parser.add_argument("--config", default="config/docs_cleaning.yaml", help="YAML config path.")
    return parser.parse_args()


def main():
    args = parse_args()
    raw = load_yaml_config(Path(args.config))

    cfg = PrepareDocsStrictConfig(
        paths=raw["paths"],
        cleaning=raw["cleaning"]
    )

    run(cfg)


if __name__ == "__main__":
    main()
