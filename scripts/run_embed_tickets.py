import argparse
from pathlib import Path
from src.pipeline import embed_tickets
from src.utils.config import load_yaml_config

def main():
    parser = argparse.ArgumentParser(description="Embed tickets.")
    parser.add_argument("--config", default="config/embed_tickets.yaml")
    args = parser.parse_args()
    cfg = embed_tickets.EmbedConfig(**load_yaml_config(Path(args.config)))
    embed_tickets.run(cfg)

if __name__ == "__main__":
    main()
