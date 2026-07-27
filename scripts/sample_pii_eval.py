#!/usr/bin/env python3
"""
Sample ~22 texts from comments_clean_deduped.csv for manual PII annotation.

Produces data/eval_pii_annotated.csv with columns:
  - id           : comment_id
  - source       : always "comment"
  - text         : the raw body text
  - detected_types: PII types the regex found (to guide annotation)
  - pii_entities : EMPTY — fill this in manually as JSON array

How to annotate pii_entities:
  [{"type":"PERSON","value":"Juan García"},{"type":"EMAIL","value":"j@e.com"}]
  Supported types: PERSON, EMAIL, PHONE, JIRA_MENTION, IP, URL
  Use [] if no PII present.

Usage:
    PYTHONPATH=. python scripts/sample_pii_eval.py
"""

import json
import re
import random
import pandas as pd
from pathlib import Path

COMMENTS_FILE = Path("results/dedup/comments_clean_deduped.csv")
OUTPUT_FILE   = Path("data/eval_pii_annotated.csv")
CHUNK_SIZE    = 50_000
RANDOM_SEED   = 42

# PII regex patterns (same as anonymizer)
RE_EMAIL      = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
RE_PHONE      = re.compile(r"(?<![\d-])(?:\+34\s?)?[6789]\d{8}\b")
RE_JIRA       = re.compile(r"\[~[a-zA-Z0-9._-]+\]")
RE_IP         = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_URL        = re.compile(r"https?://[^\s]+")
RE_NAME       = re.compile(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,}\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,}\b")

# Target counts per category — total ~22 (20-25 range adequate for thesis eval)
TARGETS = {
    "jira_only":     5,    # Jira mentions [~user]
    "email":         4,    # Has email
    "phone":         2,    # Has phone
    "multi":         2,    # Has 2+ PII types
    "name_only":     2,    # Has capitalized name, no other PII
    "no_pii":        3,    # Clean texts (false positive testing)
    "ticket_desc":   4,    # From tickets_hybrid (pre-anon) — filled below
}


def detect_pii_types(text: str) -> list[str]:
    found = []
    if RE_EMAIL.search(text):
        found.append("EMAIL")
    if RE_PHONE.search(text):
        found.append("PHONE")
    if RE_JIRA.search(text):
        found.append("JIRA_MENTION")
    if RE_IP.search(text):
        found.append("IP")
    if RE_URL.search(text):
        found.append("URL")
    if RE_NAME.search(text):
        found.append("PERSON")
    return found


def collect_comments() -> dict[str, list[dict]]:
    """Scan comments in chunks and collect candidates per category."""
    buckets: dict[str, list[dict]] = {k: [] for k in TARGETS}
    max_per_bucket = {k: v * 20 for k, v in TARGETS.items()}  # oversample then trim

    print(f"Scanning {COMMENTS_FILE} in chunks of {CHUNK_SIZE:,}...")
    chunks_read = 0

    for chunk in pd.read_csv(COMMENTS_FILE, chunksize=CHUNK_SIZE, low_memory=False):
        chunks_read += 1
        if chunks_read % 10 == 0:
            filled = sum(len(v) >= max_per_bucket[k] for k, v in buckets.items() if k != "ticket_desc")
            print(f"  Chunk {chunks_read}: {filled}/6 buckets filled")

        # Stop once all comment buckets are sufficiently full
        comment_buckets = {k: v for k, v in buckets.items() if k != "ticket_desc"}
        if all(len(v) >= max_per_bucket[k] for k, v in comment_buckets.items()):
            print("  All comment buckets filled — stopping early.")
            break

        for _, row in chunk.iterrows():
            body = str(row.get("body", "")).strip()
            if len(body) < 20 or len(body) > 1000:
                continue

            types = detect_pii_types(body)
            entry = {
                "id": row.get("comment_id", ""),
                "source": "comment",
                "text": body,
                "detected_types": ", ".join(types) if types else "",
                "pii_entities": "",
            }

            if len(types) >= 2 and len(buckets["multi"]) < max_per_bucket["multi"]:
                buckets["multi"].append(entry)
            elif "EMAIL" in types and len(buckets["email"]) < max_per_bucket["email"]:
                buckets["email"].append(entry)
            elif "PHONE" in types and len(buckets["phone"]) < max_per_bucket["phone"]:
                buckets["phone"].append(entry)
            elif types == ["JIRA_MENTION"] and len(buckets["jira_only"]) < max_per_bucket["jira_only"]:
                buckets["jira_only"].append(entry)
            elif types == ["PERSON"] and len(buckets["name_only"]) < max_per_bucket["name_only"]:
                buckets["name_only"].append(entry)
            elif not types and len(body) > 50 and len(buckets["no_pii"]) < max_per_bucket["no_pii"]:
                buckets["no_pii"].append(entry)

    return buckets


def collect_tickets() -> list[dict]:
    """
    Take 10 summaries+descriptions from tickets_clean_deduped (pre-anonymization input).
    Falls back to tickets_hybrid_final if deduped not available.
    """
    candidates = [
        Path("results/dedup/tickets_clean_deduped.csv"),
        Path("data/processed/tickets_clean.csv"),
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path, nrows=5000, low_memory=False,
                             usecols=lambda c: c in ["id", "key", "summary", "description"])
            results = []
            for _, row in df.iterrows():
                summary = str(row.get("summary", "")).strip()
                desc    = str(row.get("description", "")).strip()
                text    = f"{summary}\n{desc}".strip()
                if len(text) < 30 or len(text) > 1200:
                    continue
                types = detect_pii_types(text)
                results.append({
                    "id": row.get("key", row.get("id", "")),
                    "source": "ticket",
                    "text": text[:800],
                    "detected_types": ", ".join(types) if types else "",
                    "pii_entities": "",
                })
                if len(results) >= 200:
                    break
            return results
    return []


def main():
    random.seed(RANDOM_SEED)

    buckets = collect_comments()

    # Sample final counts from each bucket
    rows = []
    for category, target_n in TARGETS.items():
        if category == "ticket_desc":
            continue
        pool = buckets[category]
        random.shuffle(pool)
        sampled = pool[:target_n]
        print(f"  {category}: {len(sampled)}/{target_n} sampled (pool={len(pool)})")
        rows.extend(sampled)

    # Add ticket samples
    ticket_pool = collect_tickets()
    random.shuffle(ticket_pool)
    ticket_sample = ticket_pool[:TARGETS["ticket_desc"]]
    print(f"  ticket_desc: {len(ticket_sample)}/{TARGETS['ticket_desc']} sampled")
    rows.extend(ticket_sample)

    # Shuffle final list and add row numbers
    random.shuffle(rows)
    df = pd.DataFrame(rows, columns=["id", "source", "text", "detected_types", "pii_entities"])
    df = df.drop(columns=["detected_types"])
    df.insert(0, "row_n", range(1, len(df) + 1))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\n✓ Saved {len(df)} rows → {OUTPUT_FILE}")
    print("\nNext step: open the CSV and fill in the 'pii_entities' column manually.")
    print("Format: [{\"type\":\"PERSON\",\"value\":\"Juan García\"},{\"type\":\"EMAIL\",\"value\":\"j@e.com\"}]")
    print("Use []  if the text has no PII.")
    print("\nSupported types: PERSON, EMAIL, PHONE, JIRA_MENTION, IP, URL")


if __name__ == "__main__":
    main()
