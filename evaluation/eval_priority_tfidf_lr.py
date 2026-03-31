"""
Evaluate TF-IDF + Logistic Regression for ticket priority classification.

Runs stratified K-fold CV, reports per-class precision/recall/F1, overall accuracy
and macro-F1, plus training time, inference time per ticket, and peak RSS memory.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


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
class EvalConfig:
    input_csv: str
    text_cols: list[str]
    label_col: str
    n_splits: int
    random_state: int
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


def _make_vectorizer(cfg: EvalConfig) -> TfidfVectorizer:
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


def _make_logreg(cfg: EvalConfig) -> LogisticRegression:
    return LogisticRegression(
        max_iter=cfg.max_iter,
        n_jobs=-1,
        class_weight=cfg.class_weight,
        solver="saga",
        multi_class="multinomial",
    )


def evaluate(cfg: EvalConfig) -> tuple[pd.DataFrame, dict]:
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
    df = df.loc[mask].copy()
    df["priority_label"] = labels[mask].astype(str)

    if df.empty:
        raise ValueError("No rows left after priority normalization. Check label column and policies.")

    text = _build_text(df, cfg.text_cols)
    y = df["priority_label"].tolist()

    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state)

    y_true_all: list[str] = []
    y_pred_all: list[str] = []
    train_times: list[float] = []
    infer_times_ms: list[float] = []
    peak_rss_mb: list[float] = []

    process = psutil.Process()

    for train_idx, test_idx in skf.split(text, y):
        x_train = text.iloc[train_idx].tolist()
        y_train = [y[i] for i in train_idx]
        x_test = text.iloc[test_idx].tolist()
        y_test = [y[i] for i in test_idx]

        model = Pipeline(
            steps=[
                ("tfidf", _make_vectorizer(cfg)),
                ("clf", _make_logreg(cfg)),
            ]
        )

        rss_before = process.memory_info().rss
        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        t1 = time.perf_counter()
        rss_after_fit = process.memory_info().rss

        t2 = time.perf_counter()
        y_pred = model.predict(x_test).tolist()
        t3 = time.perf_counter()
        rss_after_pred = process.memory_info().rss

        train_times.append(t1 - t0)
        infer_times_ms.append(((t3 - t2) / max(len(x_test), 1)) * 1000.0)
        peak_rss = max(rss_before, rss_after_fit, rss_after_pred) / (1024 * 1024)
        peak_rss_mb.append(peak_rss)

        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)

    acc = float(accuracy_score(y_true_all, y_pred_all))
    f1_macro = float(f1_score(y_true_all, y_pred_all, average="macro"))

    report = classification_report(
        y_true_all,
        y_pred_all,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T
    report_df = report_df.rename(
        columns={
            "precision": "precision",
            "recall": "recall",
            "f1-score": "f1",
            "support": "support",
        }
    )
    # Keep only per-class rows (exclude averages for separate summary).
    per_class = report_df.loc[
        [idx for idx in report_df.index if idx not in {"accuracy", "macro avg", "weighted avg"}]
    ].copy()

    summary = {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "train_time_s_mean": float(np.mean(train_times)),
        "train_time_s_std": float(np.std(train_times, ddof=1)) if len(train_times) > 1 else 0.0,
        "infer_ms_per_ticket_mean": float(np.mean(infer_times_ms)),
        "infer_ms_per_ticket_std": float(np.std(infer_times_ms, ddof=1)) if len(infer_times_ms) > 1 else 0.0,
        "peak_rss_mb_max": float(np.max(peak_rss_mb)),
    }

    return per_class, summary


def _format_results_table(per_class: pd.DataFrame, summary: dict) -> pd.DataFrame:
    table = per_class.copy()
    table = table[["precision", "recall", "f1", "support"]]
    table = table.reset_index().rename(columns={"index": "label"})

    summary_row = {
        "label": "overall (cv)",
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "support": int(table["support"].sum()) if "support" in table else np.nan,
        "accuracy": summary["accuracy"],
        "f1_macro": summary["f1_macro"],
        "train_time_s": summary["train_time_s_mean"],
        "inference_ms": summary["infer_ms_per_ticket_mean"],
        "peak_rss_mb": summary["peak_rss_mb_max"],
    }

    table["accuracy"] = np.nan
    table["f1_macro"] = np.nan
    table["train_time_s"] = np.nan
    table["inference_ms"] = np.nan
    table["peak_rss_mb"] = np.nan

    table = pd.concat([table, pd.DataFrame([summary_row])], ignore_index=True)
    return table


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = df.values.tolist()

    def _fmt(v):
        if isinstance(v, float):
            if np.isnan(v):
                return ""
            return f"{v:.4f}"
        return str(v)

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate priority TF-IDF + Logistic Regression model.")
    parser.add_argument("--input-csv", default="results/tickets_hybrid_final.csv")
    parser.add_argument("--text-cols", nargs="+", default=["summary", "description"])
    parser.add_argument("--label-col", default="priority_name")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--vectorizer", choices=["word", "char"], default="word")
    parser.add_argument("--max-features", type=int, default=200_000)
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--no-priority-policy", choices=["drop", "medium", "low", "keep"], default="drop")
    parser.add_argument("--no-collapse-lowest", action="store_true")
    parser.add_argument("--no-collapse-highest", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = EvalConfig(
        input_csv=args.input_csv,
        text_cols=args.text_cols,
        label_col=args.label_col,
        n_splits=args.n_splits,
        random_state=args.random_state,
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
    )

    per_class, summary = evaluate(cfg)
    table = _format_results_table(per_class, summary)
    print("\nTF-IDF + Logistic Regression (5-fold CV)\n")
    print(_to_markdown(table))
    print(
        "\nNotes:"
        f"\n- Train time (mean±std per fold): {summary['train_time_s_mean']:.3f} ± {summary['train_time_s_std']:.3f} s"
        f"\n- Inference time per ticket (mean±std): {summary['infer_ms_per_ticket_mean']:.3f} ± {summary['infer_ms_per_ticket_std']:.3f} ms"
        f"\n- Peak RSS (max across folds): {summary['peak_rss_mb_max']:.1f} MB"
    )


if __name__ == "__main__":
    main()
