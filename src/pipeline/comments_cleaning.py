from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

import pandas as pd


DEFAULT_DROP_COLUMNS = [
    "author.self",
    "author.emailAddress",
    "author.avatarUrls.48x48",
    "author.avatarUrls.24x24",
    "author.avatarUrls.16x16",
    "author.avatarUrls.32x32",
    "author.displayName",
    "author.active",
    "author.timeZone",
    "updateAuthor.self",
    "updateAuthor.emailAddress",
    "updateAuthor.avatarUrls.48x48",
    "updateAuthor.avatarUrls.24x24",
    "updateAuthor.avatarUrls.16x16",
    "updateAuthor.avatarUrls.32x32",
    "updateAuthor.displayName",
    "updateAuthor.active",
    "updateAuthor.timeZone",
]

DEFAULT_RENAME_MAP = {
    "created": "created_comment",
    "updated": "updated_comment",
    "author.name": "author_name",
    "author.key": "author_key",
    "updateAuthor.name": "update_author_name",
    "updateAuthor.key": "update_author_key",
}

DEFAULT_DATE_COLUMNS = ["created_comment", "updated_comment"]
DEFAULT_CORRUPTED_BODY_VALUES = ["body"]


@dataclass
class CommentCleaningConfig:
    raw_comments_path: Path
    output_clean_path: Path
    drop_columns: List[str] | None = None
    rename_map: Dict[str, str] | None = None
    date_columns: List[str] | None = None
    corrupted_body_values: List[str] | None = None

    def __post_init__(self):
        self.drop_columns = self.drop_columns or DEFAULT_DROP_COLUMNS
        self.rename_map = self.rename_map or DEFAULT_RENAME_MAP
        self.date_columns = self.date_columns or DEFAULT_DATE_COLUMNS
        self.corrupted_body_values = self.corrupted_body_values or DEFAULT_CORRUPTED_BODY_VALUES

    @classmethod
    def from_dict(cls, data: Dict) -> "CommentCleaningConfig":
        paths = data.get("paths", {})
        return cls(
            raw_comments_path=Path(paths.get("input_csv", "")),
            output_clean_path=Path(paths.get("output_clean", "")),
            drop_columns=data.get("drop_columns"),
            rename_map=data.get("rename_map"),
            date_columns=data.get("date_columns"),
            corrupted_body_values=data.get("corrupted_body_values"),
        )


def load_comments(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        low_memory=False,
        on_bad_lines="skip",
        index_col=0,
    )


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    existing = [col for col in columns if col in df.columns]
    return df.drop(columns=existing)


def rename_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    existing = {src: dst for src, dst in mapping.items() if src in df.columns}
    return df.rename(columns=existing)


def parse_datetime_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
            df[col] = parsed.dt.tz_localize(None)
    return df


def extract_comment_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "self" not in df.columns:
        raise KeyError("'self' column is required to extract comment_id")
    df["comment_id"] = (
        df["self"]
        .astype(str)
        .str.extract(r"comment/(\d+)")
        .astype("Int64")
    )
    return df


def deduplicate_comments(df: pd.DataFrame) -> pd.DataFrame:
    if "comment_id" not in df.columns:
        return df
    return (
        df.drop_duplicates(subset="comment_id", keep="first")
        .reset_index(drop=True)
    )


def extract_ticket_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "self" not in df.columns:
        raise KeyError("'self' column is required to extract ticket_id")
    df["ticket_id"] = (
        df["self"]
        .astype(str)
        .str.extract(r"/issue/(\d+)/")
        .astype(float)
        .astype("Int64")
    )
    return df


def drop_auxiliary_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    return df.drop(columns=[col for col in columns if col in df.columns])


def remove_corrupted_rows(df: pd.DataFrame, corrupted_values: List[str]) -> pd.DataFrame:
    if "body" not in df.columns:
        return df
    return df[~df["body"].isin(corrupted_values)].copy()


def validate_required_columns(df: pd.DataFrame, required: List[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def save_comments(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run(cfg: CommentCleaningConfig) -> pd.DataFrame:
    df = load_comments(cfg.raw_comments_path)
    df = drop_columns(df, cfg.drop_columns)
    df = rename_columns(df, cfg.rename_map)
    df = parse_datetime_columns(df, cfg.date_columns)
    df = extract_comment_id(df)
    df = deduplicate_comments(df)
    df = extract_ticket_id(df)
    df = drop_auxiliary_columns(df, ["self", "id"])
    df = remove_corrupted_rows(df, cfg.corrupted_body_values)
    validate_required_columns(df, ["comment_id", "ticket_id", "body", "created_comment"])
    save_comments(df, cfg.output_clean_path)
    return df
