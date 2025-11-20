from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class DedupConfig:
    run_name: str
    paths: dict
    model: dict
    faiss: dict
    columns: dict
    cleaning: dict
    logging: dict

@dataclass
class CommentDedupConfig:
    run_name: str
    paths: dict
    model: dict
    faiss: dict
    columns: dict
    parallel: dict
    cleaning: dict

def load_yaml_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
