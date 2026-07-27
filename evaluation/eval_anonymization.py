#!/usr/bin/env python3
"""
Evaluate PII detection precision and recall against manually annotated ground truth.

This script evaluates the REAL Anonymizer (src.utils.anonymizer) — not a regex
baseline. There is no comparison/ablation variant: a single production-equivalent
evaluation is run against 55 manually annotated texts (comments + ticket descriptions).

A simplified regex fallback exists in the code only as an ImportError guard; it is
never used intentionally. If you see different numbers from two runs, check that the
real anonymizer imported correctly (no "falling back to simplified regex" warning).

Usage:
    PYTHONPATH=. python evaluation/eval_anonymization.py \\
        --input data/eval_pii_annotated.csv [--output results/pii_eval.csv]

Output:
    - Per-type Precision, Recall, F1
    - Overall Precision, Recall, F1
    - Optional CSV with per-row results saved to --output
"""

import argparse
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import pandas as pd

# ---------------------------------------------------------------------------
# Use the real anonymizer to evaluate — not a simplified regex copy.
# This ensures the evaluation reflects actual production behaviour,
# including the 479-word COMMON_TECHNICAL_WORDS blocklist, the
# PERSON_TRAILING_NOISE list, compound-name heuristics, etc.
# ---------------------------------------------------------------------------
try:
    from src.utils.anonymizer import anonymize_text, PersonMapper, AnonymizerStats
    _USE_REAL_ANONYMIZER = True
except ImportError:
    _USE_REAL_ANONYMIZER = False
    print("WARNING: could not import real anonymizer — falling back to simplified regex.", file=sys.stderr)

# Fallback patterns (used only if import fails)
RE_EMAIL     = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
RE_PHONE     = re.compile(r"(?<![\d-])(?:\+34\s?)?[6789]\d{8}\b")
RE_JIRA_USER = re.compile(r"\[~([a-zA-Z0-9._-]+)\]")
RE_IP        = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_URL       = re.compile(r"https?://[^\s]+")
RE_NAME      = re.compile(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,}(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,}){1,2}\b")
RE_DNI       = re.compile(r"\b\d{8}[A-HJ-NP-TV-Z]\b")
RE_NIE       = re.compile(r"\b[XYZ]\d{7}[A-Z]\b")
# Token pattern produced by the anonymizer (e.g. PERSON_0042, EMAIL_0001)
RE_TOKEN     = re.compile(r"\b(PERSON|USER|EMAIL|EMAILUSER|PHONE|IP|URL|DNI|NIE|ORDER|PROJECT)_\d+\b")


def detect_pii_via_anonymizer(text: str) -> list[dict]:
    """
    Run the real anonymizer on text and infer which entity types were detected
    by comparing the original text to the anonymized output.
    Returns a list of dicts with 'type' and 'value' (original value).
    """
    mapper = PersonMapper()
    stats  = AnonymizerStats()
    anon   = anonymize_text(text, mapper, stats, language="en", use_presidio=False)

    # Entities are stored in the mapper; derive detected types from stats
    detected = []
    seen = set()
    for entity_type, count in stats.entities_by_type.items():
        # Normalise to the types used in ground truth
        norm = {
            "HISPANIC_FULL_NAME_REGEX": "PERSON",
            "HISPANIC_NAME_REGEX": "PERSON",
            "HISPANIC_FUSED_FULL_REGEX": "PERSON",
            "HISPANIC_FUSED_SINGLE_REGEX": "PERSON",
            "HISPANIC_FUSED_SINGLE_MIXED_REGEX": "PERSON",
            "NAME_BEFORE_TOKEN": "PERSON",
            "JIRA_MENTION": "USER",
            "URL_USERNAME": "USER",
            "BARE_USERNAME": "USER",
            "SLACK_MENTION": "USER",
            "EMAIL_FALLBACK": "EMAIL",
            "EMAIL_LOCALPART_NAME": "EMAIL_USER",
            "EMAIL_WITH_PROJECT": "EMAIL_USER",
            "URL_FALLBACK": "URL",
            "IP_ADDRESS": "IP",
            "ORDER_CODE": "ORDER",
            "PROJECT": "PROJECT",
        }.get(entity_type, entity_type)

        key = norm
        if key not in seen:
            seen.add(key)
            # We can't recover the original value easily from stats alone,
            # so use the token pattern in the anonymized text as confirmation.
            detected.append({"type": norm, "value": f"<detected:{norm}>"})

    return detected, anon


def check_recall_via_output(anon_text: str, ground_truth: list[dict]) -> tuple[list, list]:
    """
    Check which ground truth PII values still appear verbatim in the anonymized text
    (false negatives) vs which were replaced (true positives for recall).
    """
    tp, fn = [], []
    for entity in ground_truth:
        value = entity["value"].strip()
        if value and value.lower() in anon_text.lower():
            fn.append(entity)   # still in text → missed
        else:
            tp.append(entity)   # removed → correctly anonymized
    return tp, fn


def detect_pii_fallback(text: str) -> list[dict]:
    """Simplified regex fallback used only when real anonymizer cannot be imported."""
    entities = []
    seen = set()
    def add(t, v):
        v = v.strip()
        key = (t, v.lower())
        if key not in seen:
            seen.add(key)
            entities.append({"type": t, "value": v})
    for m in RE_EMAIL.finditer(text):
        lp = m.group().split("@")[0]
        add("EMAIL_USER" if "." in lp and not lp[0].isdigit() else "EMAIL", m.group())
    for m in RE_PHONE.finditer(text):     add("PHONE", m.group())
    for m in RE_JIRA_USER.finditer(text): add("USER", f"[~{m.group(1)}]")
    for m in RE_IP.finditer(text):        add("IP", m.group())
    for m in RE_URL.finditer(text):       add("URL", m.group())
    for m in RE_NAME.finditer(text):      add("PERSON", m.group())
    for m in RE_DNI.finditer(text):       add("DNI", m.group())
    for m in RE_NIE.finditer(text):       add("NIE", m.group())
    return entities


def parse_ground_truth(raw: str) -> list[dict]:
    """Parse the pii_entities JSON column, return [] on error."""
    if pd.isna(raw) or str(raw).strip() in ("", "[]"):
        return []
    try:
        return json.loads(str(raw).strip())
    except json.JSONDecodeError:
        return []


def normalize(value: str) -> str:
    return value.strip().lower()


def match_entities(predicted: list[dict], ground_truth: list[dict]):
    """
    Match predicted vs ground truth entities by (type, normalized_value).
    Returns (tp, fp_list, fn_list).
    """
    gt_set   = {(e["type"], normalize(e["value"])) for e in ground_truth}
    pred_set = {(e["type"], normalize(e["value"])) for e in predicted}

    tp = gt_set & pred_set
    fp = pred_set - gt_set   # predicted but not in ground truth
    fn = gt_set - pred_set   # in ground truth but not predicted

    return tp, fp, fn


def evaluate(input_csv: Path, verbose: bool = False):
    # Try comma first, fall back to semicolon (Excel Spanish locale saves with ;)
    df = pd.read_csv(input_csv, engine="python", quotechar='"', on_bad_lines="skip")
    if "text" not in df.columns:
        df = pd.read_csv(input_csv, sep=";", engine="python", quotechar='"', on_bad_lines="skip")

    required = {"text", "pii_entities"}
    if not required.issubset(df.columns):
        print(f"ERROR: CSV must have columns: {required}", file=sys.stderr)
        sys.exit(1)

    # Per-type counters
    type_tp = defaultdict(int)
    type_fp = defaultdict(int)
    type_fn = defaultdict(int)

    total_tp = total_fp = total_fn = 0
    false_positives = []
    false_negatives = []

    for _, row in df.iterrows():
        text  = str(row["text"])
        gt    = parse_ground_truth(row["pii_entities"])

        if _USE_REAL_ANONYMIZER:
            # Primary method: check whether ground truth values were actually
            # removed from the anonymized text (measures real-world recall).
            _, anon_text = detect_pii_via_anonymizer(text)
            row_tp, row_fn = check_recall_via_output(anon_text, gt)
            # FP: tokens in anonymized text that replaced non-PII text
            # Approximate: count replacement tokens beyond what GT says should be there
            token_count = len(RE_TOKEN.findall(anon_text))
            expected_replacements = len(gt)
            fp_count = max(0, token_count - expected_replacements)
            tp_list = [(e["type"], e["value"].lower()) for e in row_tp]
            fp_list_items = [("PERSON", f"<false_positive_{i}>") for i in range(fp_count)]
            fn_list = [(e["type"], e["value"].lower()) for e in row_fn]
        else:
            pred = detect_pii_fallback(text)
            tp_list, fp_list_items, fn_list = match_entities(pred, gt)

        tp, fp, fn = tp_list, fp_list_items, fn_list

        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)

        for t, v in tp:
            type_tp[t] += 1
        for t, v in fp:
            type_fp[t] += 1
            false_positives.append({"row": row.get("row_n", "?"), "type": t, "value": v, "text": text[:120]})
        for t, v in fn:
            type_fn[t] += 1
            false_negatives.append({"row": row.get("row_n", "?"), "type": t, "value": v, "text": text[:120]})

    # -----------------------------------------------------------------------
    # Print results
    # -----------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("PII ANONYMIZATION EVALUATION")
    print("=" * 65)
    print(f"{'Rows evaluated:':<30} {len(df)}")
    print(f"{'Total TP (correct detections):':<30} {total_tp}")
    print(f"{'Total FP (false positives):':<30} {total_fp}")
    print(f"{'Total FN (missed PII):':<30} {total_fn}")

    overall_prec   = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1     = (2 * overall_prec * overall_recall / (overall_prec + overall_recall)
                      if (overall_prec + overall_recall) > 0 else 0.0)

    print(f"\n{'Overall Precision:':<30} {overall_prec:.3f}")
    print(f"{'Overall Recall:':<30} {overall_recall:.3f}")
    print(f"{'Overall F1:':<30} {overall_f1:.3f}")

    # Per-type table
    all_types = sorted(set(list(type_tp) + list(type_fp) + list(type_fn)))
    if all_types:
        print("\n" + "-" * 65)
        print(f"{'Type':<16} {'TP':>5} {'FP':>5} {'FN':>5} {'Precision':>10} {'Recall':>8} {'F1':>8}")
        print("-" * 65)
        for t in all_types:
            tp = type_tp[t]; fp = type_fp[t]; fn = type_fn[t]
            p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            print(f"{t:<16} {tp:>5} {fp:>5} {fn:>5} {p:>10.3f} {r:>8.3f} {f1:>8.3f}")

    # Verbose: show FP and FN details
    if verbose:
        if false_positives:
            print("\n--- FALSE POSITIVES (detected but not real PII) ---")
            for fp in false_positives:
                print(f"  Row {fp['row']} [{fp['type']}] \"{fp['value']}\"")
                print(f"    text: {fp['text']}")

        if false_negatives:
            print("\n--- FALSE NEGATIVES (real PII not detected) ---")
            for fn in false_negatives:
                print(f"  Row {fn['row']} [{fn['type']}] \"{fn['value']}\"")
                print(f"    text: {fn['text']}")

    print("\n" + "=" * 65)
    per_type_rows = []
    for t in all_types:
        tp_t = type_tp[t]; fp_t = type_fp[t]; fn_t = type_fn[t]
        p = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0
        r = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_type_rows.append({"type": t, "tp": tp_t, "fp": fp_t, "fn": fn_t,
                              "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)})
    return {
        "precision": overall_prec,
        "recall": overall_recall,
        "f1": overall_f1,
        "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "per_type": per_type_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate PII anonymizer precision/recall")
    parser.add_argument("--input", type=Path, default=Path("data/eval_pii_annotated.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/pii_eval.csv"),
                        help="Save overall metrics to CSV (default: results/pii_eval.csv)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print individual false positives and false negatives")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    metrics = evaluate(args.input, verbose=args.verbose)

    if args.output:
        import pandas as pd
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{
            "evaluator": "real_anonymizer",
            "rows": metrics.get("tp", 0) + metrics.get("fp", 0) + metrics.get("fn", 0),
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "precision": round(metrics["precision"], 3),
            "recall": round(metrics["recall"], 3),
            "f1": round(metrics["f1"], 3),
        }]).to_csv(args.output, index=False)
        print(f"Metrics saved → {args.output}")

        per_type_path = args.output.parent / (args.output.stem + "_per_type.csv")
        pd.DataFrame(metrics["per_type"]).to_csv(per_type_path, index=False)
        print(f"Per-type metrics saved → {per_type_path}")


if __name__ == "__main__":
    main()
