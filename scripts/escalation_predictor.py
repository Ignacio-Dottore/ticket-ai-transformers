#!/usr/bin/env python3
"""
Escalation Predictor (L1 triage) for TicketAI.

Trains a simple, reproducible 2-stage text classifier:
  1) Escalate vs not_escalated
  2) If escalated, predict escalate_to_key (top-N classes, else OTHER)

Recommended label column: `escalate_to_key`
Recommended text columns: `summary` + `description` (avoid `full_narrative` to prevent leakage).

Examples:
  # Train (random split)
  PYTHONPATH=. python scripts/escalation_predictor.py train \
    --input-csv results/tickets_hybrid_final.csv \
    --text-cols summary description \
    --label-col escalate_to_key \
    --output-dir results/escalation_predictor

  # Train (time split using created timestamp)
  PYTHONPATH=. python scripts/escalation_predictor.py train \
    --input-csv results/tickets_hybrid_final.csv \
    --text-cols summary description \
    --label-col escalate_to_key \
    --split time --date-col created \
    --output-dir results/escalation_predictor

  # Predict for one ticket
  PYTHONPATH=. python scripts/escalation_predictor.py predict \
    --model-dir results/escalation_predictor/<RUN_DIR> \
    --text "No aparece datos en dashboard..." --top-k 5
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_NEGATIVE_LABEL = "not_escalated"
DEFAULT_OTHER_LABEL = "OTHER"


@dataclass(frozen=True)
class TrainConfig:
    input_csv: str
    text_cols: list[str]
    label_col: str
    negative_label: str
    other_label: str
    split: str
    test_size: float
    random_state: int
    date_col: Optional[str]
    keep_top_n: int
    min_class_count: int
    vectorizer: str
    max_features: int
    ngram_min: int
    ngram_max: int
    min_df: int
    class_weight: Optional[str]
    max_iter: int
    escalate_threshold: float
    team_threshold: float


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


def _time_split(df: pd.DataFrame, date_col: str, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if date_col not in df.columns:
        raise ValueError(f"Date column not found: {date_col}")

    ts = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    df2 = df.copy()
    df2["_created_ts"] = ts

    # Keep rows with a timestamp; fall back to random split if too many are missing.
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


def _make_logreg(cfg: TrainConfig, multiclass: bool) -> LogisticRegression:
    return LogisticRegression(
        max_iter=cfg.max_iter,
        n_jobs=-1,
        class_weight=cfg.class_weight,
        solver="saga",
        multi_class="multinomial" if multiclass else "auto",
    )


def _top_k_accuracy(proba: np.ndarray, labels: list[str], y_true: list[str], k: int) -> float:
    if proba.size == 0:
        return 0.0
    label_arr = np.array(labels, dtype=object)
    topk_idx = np.argsort(-proba, axis=1)[:, :k]
    topk_labels = label_arr[topk_idx]
    hits = 0
    for i, truth in enumerate(y_true):
        if truth in set(topk_labels[i].tolist()):
            hits += 1
    return hits / len(y_true) if y_true else 0.0


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def train(cfg: TrainConfig, output_dir: Path) -> Path:
    df = pd.read_csv(cfg.input_csv, low_memory=False)
    if cfg.label_col not in df.columns:
        raise ValueError(f"Label column not found in input CSV: {cfg.label_col}")

    df = df.copy()
    df[cfg.label_col] = df[cfg.label_col].fillna(cfg.negative_label).astype(str)

    text = _build_text(df, cfg.text_cols)
    y_full = df[cfg.label_col].astype(str).tolist()

    if cfg.split == "time":
        if not cfg.date_col:
            raise ValueError("--date-col is required for --split time")
        train_df, test_df = _time_split(df.assign(_text=text), cfg.date_col, cfg.test_size)
        x_train = train_df["_text"].tolist()
        x_test = test_df["_text"].tolist()
        y_train = train_df[cfg.label_col].astype(str).tolist()
        y_test = test_df[cfg.label_col].astype(str).tolist()
    else:
        # Stratify only on the binary "escalate?" label so random splits work even
        # when there are many ultra-rare team keys (counts == 1).
        stratify_y = [1 if y != cfg.negative_label else 0 for y in y_full]
        x_train, x_test, y_train, y_test = train_test_split(
            text.tolist(),
            y_full,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=stratify_y,
        )

    # ---------------------------
    # Stage 1: escalate vs not
    # ---------------------------
    y1_train = [1 if y != cfg.negative_label else 0 for y in y_train]
    y1_test = [1 if y != cfg.negative_label else 0 for y in y_test]

    stage1 = Pipeline(
        steps=[
            ("tfidf", _make_vectorizer(cfg)),
            ("clf", _make_logreg(cfg, multiclass=False)),
        ]
    )
    stage1.fit(x_train, y1_train)

    stage1_proba = stage1.predict_proba(x_test)[:, 1]
    stage1_pred = (stage1_proba >= cfg.escalate_threshold).astype(int)

    stage1_acc = _safe_float(accuracy_score(y1_test, stage1_pred))
    stage1_f1 = _safe_float(f1_score(y1_test, stage1_pred))
    stage1_pr, stage1_rc, stage1_f1b, _ = precision_recall_fscore_support(
        y1_test, stage1_pred, average="binary", zero_division=0
    )
    try:
        stage1_auc = _safe_float(roc_auc_score(y1_test, stage1_proba))
    except Exception:
        stage1_auc = float("nan")

    # ---------------------------
    # Stage 2: which team (only escalated)
    # ---------------------------
    y2_train_raw = [y for y in y_train if y != cfg.negative_label]
    y2_test_raw = [y for y in y_test if y != cfg.negative_label]
    x2_train = [x for x, y in zip(x_train, y_train) if y != cfg.negative_label]
    x2_test = [x for x, y in zip(x_test, y_test) if y != cfg.negative_label]

    # Map rare classes to OTHER to avoid pathological tiny classes.
    # We determine the "kept" classes on the full (train) distribution for reproducibility.
    train_counts: dict[str, int] = {}
    for y in y2_train_raw:
        train_counts[y] = train_counts.get(y, 0) + 1

    kept = [k for k, _ in sorted(train_counts.items(), key=lambda kv: kv[1], reverse=True)]
    if cfg.keep_top_n > 0:
        kept = kept[: cfg.keep_top_n]
    if cfg.min_class_count > 1:
        kept = [k for k in kept if train_counts.get(k, 0) >= cfg.min_class_count]

    kept_set = set(kept)

    def map_team(label: str) -> str:
        return label if label in kept_set else cfg.other_label

    y2_train = [map_team(y) for y in y2_train_raw]
    y2_test = [map_team(y) for y in y2_test_raw]

    stage2_labels = sorted(set(y2_train))
    if len(stage2_labels) < 2:
        raise ValueError(
            "Not enough escalated classes to train stage-2. "
            "Try lowering --min-class-count / increasing --keep-top-n, or check your label column."
        )

    stage2 = Pipeline(
        steps=[
            ("tfidf", _make_vectorizer(cfg)),
            ("clf", _make_logreg(cfg, multiclass=True)),
        ]
    )
    stage2.fit(x2_train, y2_train)

    y2_pred = stage2.predict(x2_test).tolist() if x2_test else []
    stage2_acc = _safe_float(accuracy_score(y2_test, y2_pred)) if y2_test else float("nan")

    stage2_classes = stage2.named_steps["clf"].classes_.tolist()
    try:
        y2_proba = stage2.predict_proba(x2_test) if x2_test else np.zeros((0, len(stage2_classes)))
        stage2_top3 = _safe_float(_top_k_accuracy(y2_proba, stage2_classes, y2_test, k=3)) if y2_test else float("nan")
        stage2_top5 = _safe_float(_top_k_accuracy(y2_proba, stage2_classes, y2_test, k=5)) if y2_test else float("nan")
    except Exception:
        stage2_top3 = float("nan")
        stage2_top5 = float("nan")

    # ---------------------------
    # Combined eval (map rare to OTHER)
    # ---------------------------
    y_test_mapped = [y if y == cfg.negative_label else map_team(y) for y in y_test]
    final_pred: list[str] = []
    final_proba_escalate: list[float] = []
    final_proba_team: list[float] = []

    if x_test:
        # Stage1 predicted escalate?
        is_escalated_pred = stage1_pred.astype(bool)

        # Stage2 probabilities for escalated predictions only
        x2_for_pred = [x for x, esc in zip(x_test, is_escalated_pred) if esc]
        if x2_for_pred:
            p2 = stage2.predict_proba(x2_for_pred)
            labels2 = stage2.named_steps["clf"].classes_.tolist()
            best_idx = np.argmax(p2, axis=1)
            best_labels = [labels2[i] for i in best_idx]
            best_probs = [float(p2[r, i]) for r, i in enumerate(best_idx)]
        else:
            best_labels = []
            best_probs = []

        j = 0
        for p1, esc in zip(stage1_proba.tolist(), is_escalated_pred.tolist()):
            final_proba_escalate.append(float(p1))
            if not esc:
                final_pred.append(cfg.negative_label)
                final_proba_team.append(1.0 - float(p1))
            else:
                team = best_labels[j]
                team_p = best_probs[j]
                if team_p < cfg.team_threshold:
                    team = cfg.other_label
                final_pred.append(team)
                final_proba_team.append(team_p)
                j += 1

    combined_acc = _safe_float(accuracy_score(y_test_mapped, final_pred)) if final_pred else float("nan")

    report = classification_report(
        y_test_mapped,
        final_pred,
        output_dict=True,
        zero_division=0,
    )

    run_dir = output_dir / f"run_{_utc_now_compact()}"
    _ensure_dir(run_dir)

    # Save models
    joblib.dump(stage1, run_dir / "stage1_escalate_vs_not.joblib")
    joblib.dump(stage2, run_dir / "stage2_team.joblib")

    # Save metadata
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "data": {
            "rows_total": int(len(df)),
            "rows_train": int(len(x_train)),
            "rows_test": int(len(x_test)),
            "rows_escalated_train": int(len(x2_train)),
            "rows_escalated_test": int(len(x2_test)),
            "negative_label": cfg.negative_label,
            "other_label": cfg.other_label,
            "kept_stage2_labels": sorted(kept_set),
            "stage2_labels_trained": stage2_classes,
        },
        "metrics": {
            "stage1": {
                "accuracy": stage1_acc,
                "f1": stage1_f1,
                "precision": _safe_float(stage1_pr),
                "recall": _safe_float(stage1_rc),
                "roc_auc": stage1_auc,
            },
            "stage2": {
                "accuracy": stage2_acc,
                "top3_accuracy": stage2_top3,
                "top5_accuracy": stage2_top5,
            },
            "combined": {
                "accuracy": combined_acc,
            },
            "classification_report": report,
        },
    }

    with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return run_dir


def _load_models(model_dir: Path) -> tuple[Pipeline, Pipeline, dict]:
    stage1_path = model_dir / "stage1_escalate_vs_not.joblib"
    stage2_path = model_dir / "stage2_team.joblib"
    meta_path = model_dir / "metadata.json"
    if not stage1_path.exists() or not stage2_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Model dir must contain stage1/stage2 joblib + metadata.json: {model_dir}"
        )
    stage1 = joblib.load(stage1_path)
    stage2 = joblib.load(stage2_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return stage1, stage2, meta


def predict_one(
    model_dir: Path,
    text: str,
    top_k: int,
    escalate_threshold_override: Optional[float] = None,
    team_threshold_override: Optional[float] = None,
) -> None:
    stage1, stage2, meta = _load_models(model_dir)
    cfg = meta["config"]
    negative_label = cfg.get("negative_label", DEFAULT_NEGATIVE_LABEL)
    other_label = cfg.get("other_label", DEFAULT_OTHER_LABEL)
    escalate_threshold = float(cfg.get("escalate_threshold", 0.5))
    team_threshold = float(cfg.get("team_threshold", 0.0))
    if escalate_threshold_override is not None:
        escalate_threshold = float(escalate_threshold_override)
    if team_threshold_override is not None:
        team_threshold = float(team_threshold_override)

    p_escalate = float(stage1.predict_proba([text])[0, 1])
    will_escalate = p_escalate >= escalate_threshold

    print(f"p_escalate={p_escalate:.4f}  will_escalate={will_escalate}")

    if not will_escalate:
        print(f"prediction={negative_label}")
        return

    proba = stage2.predict_proba([text])[0]
    labels = stage2.named_steps["clf"].classes_.tolist()
    order = np.argsort(-proba)[: max(1, top_k)]

    print("top_predictions:")
    for idx in order:
        print(f"  {labels[idx]}  p={proba[idx]:.4f}")

    best_idx = int(order[0])
    best_label = labels[best_idx]
    best_p = float(proba[best_idx])
    if best_p < team_threshold:
        best_label = other_label
    print(f"prediction={best_label}  p_team={best_p:.4f}")


def predict_csv(
    model_dir: Path,
    input_csv: Path,
    output_csv: Path,
    text_cols: list[str],
    id_cols: list[str],
    top_k: int,
    escalate_threshold_override: Optional[float] = None,
    team_threshold_override: Optional[float] = None,
) -> None:
    stage1, stage2, meta = _load_models(model_dir)
    cfg = meta["config"]
    negative_label = cfg.get("negative_label", DEFAULT_NEGATIVE_LABEL)
    other_label = cfg.get("other_label", DEFAULT_OTHER_LABEL)
    escalate_threshold = float(cfg.get("escalate_threshold", 0.5))
    team_threshold = float(cfg.get("team_threshold", 0.0))
    if escalate_threshold_override is not None:
        escalate_threshold = float(escalate_threshold_override)
    if team_threshold_override is not None:
        team_threshold = float(team_threshold_override)

    df = pd.read_csv(input_csv, low_memory=False)
    text = _build_text(df, text_cols).tolist()

    p1 = stage1.predict_proba(text)[:, 1]
    esc = p1 >= escalate_threshold

    preds = np.array([negative_label] * len(df), dtype=object)
    p_team = (1.0 - p1).astype(float)

    if esc.any():
        idxs = np.where(esc)[0]
        text2 = [text[i] for i in idxs]
        p2 = stage2.predict_proba(text2)
        labels2 = stage2.named_steps["clf"].classes_.tolist()
        best = np.argmax(p2, axis=1)
        for r, (row_i, cls_i) in enumerate(zip(idxs.tolist(), best.tolist())):
            team = labels2[int(cls_i)]
            team_p = float(p2[r, int(cls_i)])
            if team_p < team_threshold:
                team = other_label
            preds[row_i] = team
            p_team[row_i] = team_p

    out = pd.DataFrame()
    for c in id_cols:
        if c in df.columns:
            out[c] = df[c]
    out["predicted_escalate_to_key"] = preds
    out["p_escalate"] = p1
    out["p_team"] = p_team

    # Optional: store top-k for escalated rows (wide format).
    if top_k > 0:
        labels2 = stage2.named_steps["clf"].classes_.tolist()
        top_cols = []
        for rank in range(1, top_k + 1):
            out[f"team_top{rank}"] = ""
            out[f"team_top{rank}_p"] = np.nan
            top_cols.append((f"team_top{rank}", f"team_top{rank}_p"))

        idxs = np.where(esc)[0]
        if len(idxs) > 0:
            text2 = [text[i] for i in idxs]
            p2 = stage2.predict_proba(text2)
            order = np.argsort(-p2, axis=1)[:, :top_k]
            for r, row_i in enumerate(idxs):
                for j in range(top_k):
                    cls_idx = int(order[r, j])
                    out.at[row_i, top_cols[j][0]] = labels2[cls_idx]
                    out.at[row_i, top_cols[j][1]] = float(p2[r, cls_idx])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/predict a TicketAI escalation model.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train a 2-stage escalation predictor")
    train_p.add_argument("--input-csv", default="results/tickets_hybrid_final.csv")
    train_p.add_argument("--text-cols", nargs="+", default=["summary", "description"])
    train_p.add_argument("--label-col", default="escalate_to_key")
    train_p.add_argument("--negative-label", default=DEFAULT_NEGATIVE_LABEL)
    train_p.add_argument("--other-label", default=DEFAULT_OTHER_LABEL)
    train_p.add_argument("--split", choices=["random", "time"], default="random")
    train_p.add_argument("--date-col", default=None, help="Timestamp column for --split time (e.g., created)")
    train_p.add_argument("--test-size", type=float, default=0.2)
    train_p.add_argument("--random-state", type=int, default=42)
    train_p.add_argument("--keep-top-n", type=int, default=15, help="Keep top-N escalated teams; rest -> OTHER (0 = keep all)")
    train_p.add_argument("--min-class-count", type=int, default=10, help="Min examples to keep a class in stage-2")
    train_p.add_argument("--vectorizer", choices=["word", "char"], default="word")
    train_p.add_argument("--max-features", type=int, default=200_000)
    train_p.add_argument("--ngram-min", type=int, default=1)
    train_p.add_argument("--ngram-max", type=int, default=2)
    train_p.add_argument("--min-df", type=int, default=2)
    train_p.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    train_p.add_argument("--max-iter", type=int, default=1000)
    train_p.add_argument("--escalate-threshold", type=float, default=0.5, help="Threshold for stage-1 escalate decision")
    train_p.add_argument("--team-threshold", type=float, default=0.0, help="If max team prob < threshold, output OTHER")
    train_p.add_argument("--output-dir", default="results/escalation_predictor")

    pred_p = sub.add_parser("predict", help="Predict escalation for text or a CSV")
    pred_p.add_argument("--model-dir", required=True)
    pred_input = pred_p.add_mutually_exclusive_group(required=True)
    pred_input.add_argument("--text", help="Free-text ticket content")
    pred_input.add_argument("--input-csv", help="CSV to predict for")
    pred_p.add_argument("--text-cols", nargs="+", default=["summary", "description"])
    pred_p.add_argument("--id-cols", nargs="+", default=["id", "key"])
    pred_p.add_argument("--output-csv", default="results/escalation_predictor/predictions.csv")
    pred_p.add_argument("--top-k", type=int, default=5)
    pred_p.add_argument("--escalate-threshold", type=float, default=None, help="Override stage-1 threshold (default: value from metadata)")
    pred_p.add_argument("--team-threshold", type=float, default=None, help="Override stage-2 abstain threshold (default: value from metadata)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "train":
        cfg = TrainConfig(
            input_csv=args.input_csv,
            text_cols=args.text_cols,
            label_col=args.label_col,
            negative_label=args.negative_label,
            other_label=args.other_label,
            split=args.split,
            test_size=args.test_size,
            random_state=args.random_state,
            date_col=args.date_col,
            keep_top_n=args.keep_top_n,
            min_class_count=args.min_class_count,
            vectorizer=args.vectorizer,
            max_features=args.max_features,
            ngram_min=args.ngram_min,
            ngram_max=args.ngram_max,
            min_df=args.min_df,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            max_iter=args.max_iter,
            escalate_threshold=args.escalate_threshold,
            team_threshold=args.team_threshold,
        )
        out_root = Path(args.output_dir)
        _ensure_dir(out_root)
        run_dir = train(cfg, out_root)
        try:
            with open(run_dir / "metadata.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
            stage1 = meta.get("metrics", {}).get("stage1", {})
            stage2 = meta.get("metrics", {}).get("stage2", {})
            combined = meta.get("metrics", {}).get("combined", {})
            print(
                "Metrics: "
                f"stage1_f1={float(stage1.get('f1', float('nan'))):.3f} "
                f"stage2_acc={float(stage2.get('accuracy', float('nan'))):.3f} "
                f"combined_acc={float(combined.get('accuracy', float('nan'))):.3f}"
            )
        except Exception:
            pass
        print(f"✓ Saved model run to: {run_dir}")
        print(f"- stage1: {run_dir / 'stage1_escalate_vs_not.joblib'}")
        print(f"- stage2: {run_dir / 'stage2_team.joblib'}")
        print(f"- metrics: {run_dir / 'metadata.json'}")
        return

    if args.command == "predict":
        model_dir = Path(args.model_dir)
        if args.text:
            predict_one(
                model_dir=model_dir,
                text=args.text,
                top_k=args.top_k,
                escalate_threshold_override=args.escalate_threshold,
                team_threshold_override=args.team_threshold,
            )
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
            escalate_threshold_override=args.escalate_threshold,
            team_threshold_override=args.team_threshold,
        )
        print(f"✓ Wrote predictions: {output_csv}")
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    # Allow opt-in fast tokenizer parallelism if used in the future.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
