from pathlib import Path
import argparse

from src.pipeline import comments_dedup
from src.utils.config import load_yaml_config  # assumes returns dict


def parse_args():
    parser = argparse.ArgumentParser(description="Run comments dedup pipeline.")
    parser.add_argument(
        "--config",
        default="config/dedup_comments.yaml",
        help="Path to comment dedup YAML config.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_dict = load_yaml_config(Path(args.config))
    cfg = comments_dedup.CommentDedupConfig.from_dict(cfg_dict)
    comments_dedup.run(cfg)


if __name__ == "__main__":
    main()
