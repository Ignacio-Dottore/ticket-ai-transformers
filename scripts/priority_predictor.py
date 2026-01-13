#!/usr/bin/env python3
"""
Priority (criticity) predictor for TicketAI.

Trains a triage-friendly classifier by collapsing rare labels:
  - "highest" -> "high" (default)
  - "lowest" -> "low"
  - "no priority" -> dropped by default
  - keeps: high, medium, low (and "highest" if not collapsed)

Recommended text columns: summary + description.

Examples:
  # Train (random split)
  PYTHONPATH=. python scripts/priority_predictor.py train \
    --input-csv results/tickets_hybrid_final.csv \
    --text-cols summary description \
    --label-col priority_name \
    --output-dir results/priority_predictor

  # Predict a single ticket
  PYTHONPATH=. python scripts/priority_predictor.py predict \
    --model-dir results/priority_predictor/<RUN_DIR> \
    --text "No aparece datos en dashboard..." --top-k 4
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_UNKNOWN_LABEL = "UNKNOWN"

ISSUE_TYPE_NORMALIZATION = {
    "subtask": "subtask",
    "sub-task": "subtask",
    "subtarea": "subtask",
    "task": "task",
    "tarea": "task",
    "story": "story",
    "historia": "story",
    "mejoras": "mejora",
    "mejora": "mejora",
    "improvement": "mejora",
}


@dataclass(frozen=True)
class TrainConfig:
    input_csv: str
    text_cols: list[str]
    label_col: str
    split: str
    test_size: float
    random_state: int
    date_col: Optional[str]
    vectorizer: str
    max_features: int
    ngram_min: int
    ngram_max: int
    min_df: int
    class_weight: Optional[str]
    max_iter: int
    no_priority_policy: str
    collapse_lowest: bool
    collapse_highest: bool
    unknown_label: str
    high_threshold: float
    high_fallback: str


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _build_text(df: pd.DataFrame, text_cols: Iterable[str]) -> pd.Series:
    missing = [col for col in text_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing text columns in input CSV: {missing}")
    parts = []
    for col in text_cols:
        parts.append(df[col].fillna("").astype(str))
    return pd.Series(["\n".join(items) for items in zip(*parts)], index=df.index)


def _normalize_issue_type_column(series: pd.Series) -> pd.Series:
    def _norm(value: str) -> str:
        v = (value or "").strip().lower()
        if not v:
            return ""
        return ISSUE_TYPE_NORMALIZATION.get(v, v)

    return series.fillna("").astype(str).map(_norm)


def _time_split(df: pd.DataFrame, date_col: str, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if date_col not in df.columns:
        raise ValueError(f"Date column not found: {date_col}")

    ts = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    df2 = df.copy()
    df2["_created_ts"] = ts

    missing = df2["_created_ts"].isna().sum()
    if missing / max(len(df2), 1) > 0.25:
        raise ValueError(
            f"Too many missing/invalid timestamps in '{date_col}' ({missing:,}/{len(df2):,}). "
            "Use --split random or choose a different --date-col."
        )

    df2 = df2.sort_values("_created_ts").drop(columns=["_created_ts"])
    cut = int(round((1.0 - test_size) * len(df2)))
    cut = max(1, min(cut, len(df2) - 1))
    return df2.iloc[:cut].copy(), df2.iloc[cut:].copy()


def _make_vectorizer(cfg: TrainConfig) -> TfidfVectorizer:
    if cfg.vectorizer == "word":
        return TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(cfg.ngram_min, cfg.ngram_max),
            min_df=cfg.min_df,
            max_features=cfg.max_features,
            sublinear_tf=True,
        )
    if cfg.vectorizer == "char":
        return TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(cfg.ngram_min, cfg.ngram_max),
            min_df=cfg.min_df,
            max_features=cfg.max_features,
            sublinear_tf=True,
        )
    raise ValueError(f"Unknown vectorizer: {cfg.vectorizer}")


def _make_logreg(cfg: TrainConfig) -> LogisticRegression:
    return LogisticRegression(
        max_iter=cfg.max_iter,
        n_jobs=-1,
        class_weight=cfg.class_weight,
        solver="saga",
        multi_class="multinomial",
    )


def _normalize_priority(
    value: str,
    no_priority_policy: str,
    collapse_lowest: bool,
    collapse_highest: bool,
) -> Optional[str]:
    v = (value or "").strip().lower()
    if v in {"", "nan", "none", "null"}:
        return None

    if v == "no priority":
        if no_priority_policy == "drop":
            return None
        if no_priority_policy in {"medium", "low"}:
            return no_priority_policy
        if no_priority_policy == "keep":
            return "no priority"
        raise ValueError(f"Unknown no_priority_policy: {no_priority_policy}")

    if v == "highest":
        return "high" if collapse_highest else "highest"

    if v == "lowest":
        return "low" if collapse_lowest else "lowest"

    if v in {"highest", "high", "medium", "low"}:
        return v

    return None


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _apply_high_threshold(
    labels: list[str],
    proba: np.ndarray,
    preds: list[str],
    threshold: float,
    fallback: str,
    unknown_label: str,
) -> tuple[list[str], list[float]]:
    if threshold <= 0.0:
        pred_probs = []
        for i, pred in enumerate(preds):
            pred_probs.append(float(proba[i, labels.index(pred)]))
        return preds, pred_probs

    if "high" not in labels:
        pred_probs = []
        for i, pred in enumerate(preds):
            pred_probs.append(float(proba[i, labels.index(pred)]))
        return preds, pred_probs

    idx_high = labels.index("high")
    fallback_label = unknown_label if fallback == "unknown" else fallback
    adjusted = []
    adjusted_p = []

    for i, pred in enumerate(preds):
        pred_label = pred
        pred_p = float(proba[i, labels.index(pred)])
        if pred_label == "high":
            p_high = float(proba[i, idx_high])
            if p_high < threshold:
                pred_label = fallback_label
                if pred_label in labels:
                    pred_p = float(proba[i, labels.index(pred_label)])
                else:
                    pred_p = p_high
        adjusted.append(pred_label)
        adjusted_p.append(pred_p)

    return adjusted, adjusted_p

def train(cfg: TrainConfig, output_dir: Path) -> Path:
    df = pd.read_csv(cfg.input_csv, low_memory=False)
    if cfg.label_col not in df.columns:
        raise ValueError(f"Label column not found in input CSV: {cfg.label_col}")

    df = df.copy()
    if "issue_type_name" in cfg.text_cols and "issue_type_name" in df.columns:
        df["issue_type_name"] = _normalize_issue_type_column(df["issue_type_name"])
    labels = df[cfg.label_col].astype(str).apply(
        lambda v: _normalize_priority(
            v,
            cfg.no_priority_policy,
            cfg.collapse_lowest,
            cfg.collapse_highest,
        )
    )
    mask = labels.notna()
    dropped = int((~mask).sum())
    df = df.loc[mask].copy()
    df["priority_label"] = labels[mask].astype(str)

    if df.empty:
        raise ValueError("No rows left after priority normalization. Check label column and policies.")

    text = _build_text(df, cfg.text_cols)
    y_full = df["priority_label"].tolist()

    if cfg.split == "time":
        if not cfg.date_col:
            raise ValueError("--date-col is required for --split time")
        train_df, test_df = _time_split(df.assign(_text=text), cfg.date_col, cfg.test_size)
        x_train = train_df["_text"].tolist()
        x_test = test_df["_text"].tolist()
        y_train = train_df["priority_label"].tolist()
        y_test = test_df["priority_label"].tolist()
    else:
        x_train, x_test, y_train, y_test = train_test_split(
            text.tolist(),
            y_full,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=y_full,
        )

    model = Pipeline(
        steps=[
            ("tfidf", _make_vectorizer(cfg)),
            ("clf", _make_logreg(cfg)),
        ]
    )
    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)
    labels = model.named_steps["clf"].classes_.tolist()
    y_pred = model.predict(x_test).tolist()
    y_pred, _ = _apply_high_threshold(
        labels=labels,
        proba=proba,
        preds=y_pred,
        threshold=cfg.high_threshold,
        fallback=cfg.high_fallback,
        unknown_label=cfg.unknown_label,
    )

    acc = _safe_float(accuracy_score(y_test, y_pred))
    f1_macro = _safe_float(f1_score(y_test, y_pred, average="macro"))
    f1_weighted = _safe_float(f1_score(y_test, y_pred, average="weighted"))

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    run_dir = output_dir / f"run_{_utc_now_compact()}"
    _ensure_dir(run_dir)

    joblib.dump(model, run_dir / "priority_model.joblib")

    label_counts = df["priority_label"].value_counts().to_dict()

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "data": {
            "rows_total": int(len(df) + dropped),
            "rows_used": int(len(df)),
            "rows_dropped": dropped,
            "label_counts": label_counts,
        },
        "metrics": {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "classification_report": report,
        },
    }

    with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return run_dir


def _load_model(model_dir: Path) -> tuple[Pipeline, dict]:
    model_path = model_dir / "priority_model.joblib"
    meta_path = model_dir / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Model dir must contain priority_model.joblib + metadata.json: {model_dir}"
        )
    model = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def predict_one(model_dir: Path, text: str, top_k: int) -> None:
    model, meta = _load_model(model_dir)
    cfg = meta.get("config", {})
    high_threshold = float(cfg.get("high_threshold", 0.0))
    high_fallback = cfg.get("high_fallback", "medium")
    unknown_label = cfg.get("unknown_label", DEFAULT_UNKNOWN_LABEL)
    proba = model.predict_proba([text])[0]
    labels = model.named_steps["clf"].classes_.tolist()
    order = np.argsort(-proba)[: max(1, top_k)]

    print("top_predictions:")
    for idx in order:
        print(f"  {labels[idx]}  p={proba[idx]:.4f}")

    best_idx = int(order[0])
    raw_pred = labels[best_idx]
    raw_p = float(proba[best_idx])
    adj_pred, adj_p = _apply_high_threshold(
        labels=labels,
        proba=np.array([proba]),
        preds=[raw_pred],
        threshold=high_threshold,
        fallback=high_fallback,
        unknown_label=unknown_label,
    )
    print(f"prediction={adj_pred[0]}  p={adj_p[0]:.4f}")


def predict_csv(
    model_dir: Path,
    input_csv: Path,
    output_csv: Path,
    text_cols: list[str],
    id_cols: list[str],
    top_k: int,
) -> None:
    model, meta = _load_model(model_dir)
    cfg = meta.get("config", {})
    high_threshold = float(cfg.get("high_threshold", 0.0))
    high_fallback = cfg.get("high_fallback", "medium")
    unknown_label = cfg.get("unknown_label", DEFAULT_UNKNOWN_LABEL)
    df = pd.read_csv(input_csv, low_memory=False)
    if "issue_type_name" in text_cols and "issue_type_name" in df.columns:
        df["issue_type_name"] = _normalize_issue_type_column(df["issue_type_name"])
    text = _build_text(df, text_cols).tolist()

    proba = model.predict_proba(text)
    labels = model.named_steps["clf"].classes_.tolist()
    best = np.argmax(proba, axis=1)
    raw_preds = [labels[i] for i in best.tolist()]
    preds, pred_probs = _apply_high_threshold(
        labels=labels,
        proba=proba,
        preds=raw_preds,
        threshold=high_threshold,
        fallback=high_fallback,
        unknown_label=unknown_label,
    )

    out = pd.DataFrame()
    for c in id_cols:
        if c in df.columns:
            out[c] = df[c]
    out["predicted_priority"] = preds
    out["p_priority"] = pred_probs

    if top_k > 0:
        top_cols = []
        for rank in range(1, top_k + 1):
            out[f"priority_top{rank}"] = ""
            out[f"priority_top{rank}_p"] = np.nan
            top_cols.append((f"priority_top{rank}", f"priority_top{rank}_p"))

        order = np.argsort(-proba, axis=1)[:, :top_k]
        for r in range(len(df)):
            for j in range(top_k):
                cls_idx = int(order[r, j])
                out.at[r, top_cols[j][0]] = labels[cls_idx]
                out.at[r, top_cols[j][1]] = float(proba[r, cls_idx])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/predict a TicketAI priority model.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train a priority predictor")
    train_p.add_argument("--input-csv", default="results/tickets_hybrid_final.csv")
    train_p.add_argument("--text-cols", nargs="+", default=["summary", "description"])
    train_p.add_argument("--label-col", default="priority_name")
    train_p.add_argument("--split", choices=["random", "time"], default="random")
    train_p.add_argument("--date-col", default=None, help="Timestamp column for --split time (e.g., created)")
    train_p.add_argument("--test-size", type=float, default=0.2)
    train_p.add_argument("--random-state", type=int, default=42)
    train_p.add_argument("--vectorizer", choices=["word", "char"], default="word")
    train_p.add_argument("--max-features", type=int, default=200_000)
    train_p.add_argument("--ngram-min", type=int, default=1)
    train_p.add_argument("--ngram-max", type=int, default=2)
    train_p.add_argument("--min-df", type=int, default=2)
    train_p.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    train_p.add_argument("--max-iter", type=int, default=1000)
    train_p.add_argument("--no-priority-policy", choices=["drop", "medium", "low", "keep"], default="drop")
    train_p.add_argument("--no-collapse-lowest", action="store_true", help="Keep 'lowest' as its own label")
    train_p.add_argument("--no-collapse-highest", action="store_true", help="Keep 'highest' as its own label")
    train_p.add_argument("--high-threshold", type=float, default=0.0, help="Only keep 'high' if p_high >= threshold")
    train_p.add_argument("--high-fallback", choices=["medium", "low", "unknown"], default="medium")
    train_p.add_argument("--unknown-label", default=DEFAULT_UNKNOWN_LABEL)
    train_p.add_argument("--output-dir", default="results/priority_predictor")

    pred_p = sub.add_parser("predict", help="Predict priority for text or a CSV")
    pred_p.add_argument("--model-dir", required=True)
    pred_input = pred_p.add_mutually_exclusive_group(required=True)
    pred_input.add_argument("--text", help="Free-text ticket content")
    pred_input.add_argument("--input-csv", help="CSV to predict for")
    pred_p.add_argument("--text-cols", nargs="+", default=["summary", "description"])
    pred_p.add_argument("--id-cols", nargs="+", default=["id", "key"])
    pred_p.add_argument("--output-csv", default="results/priority_predictor/predictions.csv")
    pred_p.add_argument("--top-k", type=int, default=4)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "train":
        cfg = TrainConfig(
            input_csv=args.input_csv,
            text_cols=args.text_cols,
            label_col=args.label_col,
            split=args.split,
            test_size=args.test_size,
            random_state=args.random_state,
            date_col=args.date_col,
            vectorizer=args.vectorizer,
            max_features=args.max_features,
            ngram_min=args.ngram_min,
            ngram_max=args.ngram_max,
            min_df=args.min_df,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            max_iter=args.max_iter,
            no_priority_policy=args.no_priority_policy,
            collapse_lowest=not args.no_collapse_lowest,
            collapse_highest=not args.no_collapse_highest,
            unknown_label=args.unknown_label,
            high_threshold=args.high_threshold,
            high_fallback=args.high_fallback,
        )
        out_root = Path(args.output_dir)
        _ensure_dir(out_root)
        run_dir = train(cfg, out_root)
        try:
            with open(run_dir / "metadata.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
            metrics = meta.get("metrics", {})
            print(
                "Metrics: "
                f"acc={float(metrics.get('accuracy', float('nan'))):.3f} "
                f"f1_macro={float(metrics.get('f1_macro', float('nan'))):.3f} "
                f"f1_weighted={float(metrics.get('f1_weighted', float('nan'))):.3f}"
            )
        except Exception:
            pass
        print(f"✓ Saved model run to: {run_dir}")
        print(f"- model: {run_dir / 'priority_model.joblib'}")
        print(f"- metrics: {run_dir / 'metadata.json'}")
        return

    if args.command == "predict":
        model_dir = Path(args.model_dir)
        if args.text:
            predict_one(model_dir=model_dir, text=args.text, top_k=args.top_k)
            return

        input_csv = Path(args.input_csv)
        output_csv = Path(args.output_csv)
        predict_csv(
            model_dir=model_dir,
            input_csv=input_csv,
            output_csv=output_csv,
            text_cols=args.text_cols,
            id_cols=args.id_cols,
            top_k=args.top_k,
        )
        print(f"✓ Wrote predictions: {output_csv}")
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
