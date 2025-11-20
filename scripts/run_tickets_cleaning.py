from pathlib import Path
import argparse

from src.pipeline import tickets_cleaning
from src.utils.config import load_yaml_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run tickets data-cleaning pipeline.")
    parser.add_argument(
        "--config",
        default="config/tickets_cleaning.yaml",
        help="Path to the ticket-cleaning YAML config.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg = load_yaml_config(Path(args.config))
    cfg = tickets_cleaning.DataCleaningConfig(
        raw_tickets_path=Path(raw_cfg["paths"]["input_csv"]),
        output_clean_path=Path(raw_cfg["paths"]["output_clean"]),
        drop_columns=raw_cfg.get("drop_columns"),
        rename_map=raw_cfg.get("rename_map"),
    )
    tickets_cleaning.run(cfg)


if __name__ == "__main__":
    main()
