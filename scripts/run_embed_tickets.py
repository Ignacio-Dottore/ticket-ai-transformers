from pathlib import Path
import argparse
import logging
import sys

from src.pipeline import embed_tickets
from src.utils.config import load_yaml_config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Embed ticket full_narrative texts."
    )
    parser.add_argument(
        "--config",
        default="config/embed_tickets.yaml",
        help="Path to the YAML config.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg = load_yaml_config(Path(args.config))

    cfg = embed_tickets.EmbedConfig(
        run_name=raw_cfg["run_name"],
        paths=raw_cfg["paths"],
        model=raw_cfg["model"],
        seed=raw_cfg["seed"],
        logging=raw_cfg["logging"],
    )

    embed_tickets.run(cfg)


if __name__ == "__main__":
    main()
