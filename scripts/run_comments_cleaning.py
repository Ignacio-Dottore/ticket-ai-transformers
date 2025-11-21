from pathlib import Path
import argparse

from src.pipeline import comments_cleaning  # create this module similar to data_cleaning
from src.utils.config import load_yaml_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run comments cleaning pipeline.")
    parser.add_argument(
        "--config",
        default="config/comments_cleaning.yaml",
        help="Path to the comment-cleaning YAML config.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_dict = load_yaml_config(Path(args.config))
    cfg = comments_cleaning.CommentCleaningConfig.from_dict(cfg_dict)
    comments_cleaning.run(cfg)


if __name__ == "__main__":
    main()
