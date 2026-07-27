#!/usr/bin/env python3
"""
Generate a grounded RAG evaluation set from the actual corpus.

The previous eval set (data/eval_rag_queries.csv) included many generic ITIL /
generic IT questions that the corpus cannot answer — half of those queries
scored context_precision=0, making faithfulness essentially impossible.

This script samples real source content (closed tickets with resolutions +
descriptive doc chunks) and uses gpt-4o-mini to write ONE natural user query
whose answer is literally present in that source.

Output: data/eval_rag_queries_v2.csv
    columns: query, category, language, source_type, source_id, source_excerpt

Usage:
    PYTHONPATH=. python scripts/generate_eval_rag_queries.py \
        --n-tickets 30 --n-docs 20 \
        --output data/eval_rag_queries_v2.csv
"""

import argparse
import json
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

warnings.filterwarnings("ignore")
load_dotenv()


GEN_PROMPT = """\
You are creating evaluation queries for a Retrieval-Augmented Generation system.

Below is a single source excerpt from a corpus about a water management / SaaS
ticketing system (Go Aigua / Nexus / MTM / Avalon). Your task: write ONE realistic
user question that this excerpt DIRECTLY answers using only its own content.

Rules:
- The question must be answerable using ONLY the information in this excerpt.
- Do NOT ask about generic ITIL theory, generic IT topics, or anything not
  specific to this excerpt.
- The question should sound natural — like something a real user would type
  into a help system (not a quiz question and not a paraphrase of the excerpt).
- Avoid mentioning specific IDs, codes, or person names from the excerpt; the
  user wouldn't already know those. Frame the question in terms of the
  underlying issue, procedure, or concept.
- Categorize the question as one of:
    "how_to"          — asks how to do something / configure / use a feature
    "troubleshooting" — asks why something is failing or how to fix an error
    "explanation"     — asks what something is, how it works, or what it means
- Detect the language of the excerpt (es or en) and write the question in
  the SAME language.

Source type: {source_type}
Source excerpt:
\"\"\"
{excerpt}
\"\"\"

Reply with a JSON object and NOTHING else:
{{"language": "es" or "en",
  "category": "how_to" | "troubleshooting" | "explanation",
  "question": "..."}}
"""


def call_llm(client: OpenAI, prompt: str, model: str = "gpt-4o-mini",
             temperature: float = 0.3, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=200,
            )
            text = resp.choices[0].message.content.strip()
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                obj = json.loads(m.group())
                if {"language", "category", "question"} <= obj.keys():
                    return obj
        except Exception as e:
            if attempt == retries - 1:
                print(f"  LLM call failed: {e}", file=sys.stderr)
            time.sleep(1)
    return None


def sample_tickets(path: Path, n: int, seed: int = 42) -> pd.DataFrame:
    """Stratified sample of resolved tickets with substantive narratives."""
    tk = pd.read_csv(path, low_memory=False)
    nlen = tk["full_narrative"].fillna("").str.len()
    mask = (
        (tk["is_resolved"] == True) &
        (tk["resolution_name"].isin(["ready", "done"])) &
        (nlen.between(500, 2500))
    )
    pool = tk.loc[mask, ["key", "summary", "full_narrative", "resolution_name"]].copy()
    # Drop near-duplicate summaries to avoid asking similar questions twice
    pool["summary_norm"] = pool["summary"].fillna("").str.lower().str.strip()
    pool = pool.drop_duplicates(subset="summary_norm")
    print(f"  Ticket pool after filtering: {len(pool)}")
    return pool.sample(n=min(n, len(pool)), random_state=seed)


_EN_MARKERS = re.compile(r"\b(the|and|of|to|is|that|for|with|this|are|from|on)\b", re.I)
_ES_MARKERS = re.compile(r"\b(el|la|de|los|las|que|para|con|este|esta|en|por|son)\b", re.I)


def _detect_lang(text: str) -> str:
    """Cheap language heuristic by stopword frequency."""
    if not isinstance(text, str) or not text:
        return "und"
    en = len(_EN_MARKERS.findall(text))
    es = len(_ES_MARKERS.findall(text))
    if en >= es * 1.3 and en >= 3:
        return "en"
    if es >= en * 1.3 and es >= 3:
        return "es"
    return "und"


def sample_docs(path: Path, n: int, n_en: int = 0, seed: int = 42) -> pd.DataFrame:
    """Sample descriptive doc chunks (prose, not config dumps).

    If n_en > 0, stratify the sample to draw n_en English chunks and (n - n_en)
    Spanish chunks. Otherwise sample uniformly from the prose pool.
    """
    docs = pd.read_csv(path)
    docs["len"] = docs["clean_text"].str.len()
    docs["n_words"] = docs["clean_text"].str.split().str.len()
    docs["has_sentence"] = docs["clean_text"].str.contains(
        r"[.!?]\s+[A-ZÁÉÍÓÚÑ]", regex=True, na=False
    )
    pool = docs[
        (docs["len"].between(350, 520)) &
        (docs["has_sentence"]) &
        (docs["n_words"] > 50)
    ].copy()
    pool = (
        pool.sort_values(["doc_id", "chunk_index"])
            .groupby("doc_id").head(2)
            .reset_index(drop=True)
    )
    pool["lang_hint"] = pool["clean_text"].apply(_detect_lang)
    print(f"  Doc chunk pool: {len(pool)}  "
          f"(en={int((pool['lang_hint']=='en').sum())}, "
          f"es={int((pool['lang_hint']=='es').sum())}, "
          f"und={int((pool['lang_hint']=='und').sum())})")

    if n_en > 0:
        en_pool = pool[pool["lang_hint"] == "en"]
        es_pool = pool[pool["lang_hint"].isin(["es", "und"])]
        take_en = min(n_en, len(en_pool))
        take_es = min(n - take_en, len(es_pool))
        en_sample = en_pool.sample(n=take_en, random_state=seed) if take_en else en_pool.iloc[:0]
        es_sample = es_pool.sample(n=take_es, random_state=seed) if take_es else es_pool.iloc[:0]
        out = pd.concat([en_sample, es_sample]).sample(frac=1, random_state=seed)
        print(f"  Sampled: en={take_en}, es/und={take_es}")
        return out
    return pool.sample(n=min(n, len(pool)), random_state=seed)


def generate_query_for_row(client: OpenAI, source_type: str, excerpt: str,
                           model: str) -> dict | None:
    prompt = GEN_PROMPT.format(source_type=source_type, excerpt=excerpt[:1800])
    return call_llm(client, prompt, model=model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", type=Path,
                        default=Path("results/tickets_hybrid_final.csv"))
    parser.add_argument("--docs", type=Path,
                        default=Path("results/documentation_clean.csv"))
    parser.add_argument("--n-tickets", type=int, default=30)
    parser.add_argument("--n-docs", type=int, default=20)
    parser.add_argument("--n-en-docs", type=int, default=0,
                        help="Of --n-docs, how many should be English-heavy chunks. "
                             "Use to rebalance language coverage when tickets are nearly all ES.")
    parser.add_argument("--output", type=Path,
                        default=Path("data/eval_rag_queries_v2.csv"))
    parser.add_argument("--gen-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)

    random.seed(args.seed)

    print("Sampling tickets...")
    ticket_sample = sample_tickets(args.tickets, args.n_tickets, seed=args.seed)
    print("Sampling docs...")
    doc_sample = sample_docs(args.docs, args.n_docs, n_en=args.n_en_docs, seed=args.seed)

    rows: list[dict] = []

    print(f"\nGenerating queries from {len(ticket_sample)} tickets...")
    for i, r in enumerate(ticket_sample.itertuples(index=False), start=1):
        excerpt = f"Summary: {r.summary}\n\nNarrative: {r.full_narrative}"
        result = generate_query_for_row(client, "ticket", excerpt, args.gen_model)
        if result is None:
            print(f"  [{i}/{len(ticket_sample)}] ticket {r.key}: SKIPPED (LLM failed)")
            continue
        rows.append({
            "query": result["question"],
            "category": result["category"],
            "language": result["language"],
            "source_type": "ticket",
            "source_id": r.key,
            "source_excerpt": excerpt[:500],
        })
        print(f"  [{i}/{len(ticket_sample)}] {result['language']}/{result['category']:<15} {result['question'][:80]}")

    print(f"\nGenerating queries from {len(doc_sample)} doc chunks...")
    for i, r in enumerate(doc_sample.itertuples(index=False), start=1):
        excerpt = r.clean_text
        result = generate_query_for_row(client, "documentation chunk", excerpt, args.gen_model)
        if result is None:
            print(f"  [{i}/{len(doc_sample)}] {r.doc_id} chunk={r.chunk_index}: SKIPPED")
            continue
        rows.append({
            "query": result["question"],
            "category": result["category"],
            "language": result["language"],
            "source_type": "doc",
            "source_id": f"{r.doc_id}#chunk{r.chunk_index}",
            "source_excerpt": excerpt[:500],
        })
        print(f"  [{i}/{len(doc_sample)}] {result['language']}/{result['category']:<15} {result['question'][:80]}")

    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nSaved {len(df)} grounded eval queries → {args.output}")
    print()
    print("Breakdown:")
    print("  by source_type:"); print(df["source_type"].value_counts().to_string())
    print("  by language:");    print(df["language"].value_counts().to_string())
    print("  by category:");    print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
