"""
Thin wrapper to run the documentation OCR pipeline.

Usage:
    python run_ocr_extract_docs.py --config configs/config_docs.yaml
"""

import argparse
from src.pipeline.ocr_extract_docs import load_config, setup_logging, run_pipeline, log


def main():
  parser = argparse.ArgumentParser(
    description="Run documentation OCR + chunk pipeline."
  )
  parser.add_argument(
    "--config",
    type=str,
    default="config/ocr_extract_docs.yaml",
    help="Path to config_docs.yaml",
  )
  args = parser.parse_args()

  cfg = load_config(args.config)
  setup_logging(cfg.paths.log_file)

  log.info("Starting documentation OCR pipeline (runner)...")
  run_pipeline(cfg)


if __name__ == "__main__":
  main()
