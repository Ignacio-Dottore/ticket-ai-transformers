"""
Run Prepare Narratives Script with GDPR-safe Anonymization

Usage:
    # With anonymization (default, RECOMMENDED)
    python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml

    # Without anonymization (testing only)
    python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml --no-anonymization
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

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare full narratives and comment embeddings dataset (with GDPR anonymization)."
    )
    parser.add_argument(
        "--config",
        default="config/prepare_narratives.yaml",
        help="Path to the YAML config.",
    )
    parser.add_argument(
        "--no-anonymization",
        action="store_true",
        help="Disable GDPR anonymization (NOT recommended for production data)"
    )
    parser.add_argument(
        "--mapping-file",
        type=Path,
        default=None,
        help="Override anonymization mapping file path"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg = load_yaml_config(Path(args.config))

    # Get anonymization settings from config or args
    enable_anonymization = not args.no_anonymization
    if "anonymization" in raw_cfg:
        enable_anonymization = raw_cfg["anonymization"].get("enabled", True) and not args.no_anonymization

    mapping_file = args.mapping_file
    if mapping_file is None and "anonymization" in raw_cfg:
        mapping_file = raw_cfg["anonymization"].get("mapping_file")
    if mapping_file:
        mapping_file = Path(mapping_file)

    # Display configuration
    logger.info("=" * 80)
    logger.info("PREPARE NARRATIVES PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Config file: {args.config}")
    logger.info(f"GDPR anonymization: {'ENABLED ✓' if enable_anonymization else 'DISABLED ⚠'}")
    if enable_anonymization and mapping_file:
        logger.info(f"Mapping file: {mapping_file}")
    logger.info("=" * 80)

    # Warning if anonymization is disabled
    if not enable_anonymization:
        logger.warning("")
        logger.warning("⚠" * 40)
        logger.warning("ANONYMIZATION IS DISABLED")
        logger.warning("This mode should ONLY be used for testing with synthetic data.")
        logger.warning("NEVER use real user data without anonymization!")
        logger.warning("⚠" * 40)
        logger.warning("")

    cfg = prepare_narratives.PrepareNarrativesConfig(
        tickets_deduped=Path(raw_cfg["paths"]["tickets_deduped"]),
        comments_deduped=Path(raw_cfg["paths"]["comments_deduped"]),
        output_narratives=Path(raw_cfg["paths"]["output_narratives"]),
        output_hybrid=Path(raw_cfg["paths"]["output_hybrid"]),
        output_comments_for_embeddings=Path(raw_cfg["paths"]["output_comments_for_embeddings"]),
        anonymization_mapping=mapping_file,
        enable_anonymization=enable_anonymization,
    )

    prepare_narratives.run(cfg)


if __name__ == "__main__":
    main()
