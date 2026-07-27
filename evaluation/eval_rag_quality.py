#!/usr/bin/env python3
"""
LLM-as-judge evaluation for RAG pipeline quality.

For each query in the eval set this script:
  1. Runs the RAG pipeline to get answer + context
  2. Calls GPT-4o-mini as judge for three metrics:
       - faithfulness  : 0/1 — answer only uses info from context
       - answer_relevance : 1-5 — how well the answer addresses the query
       - context_precision : 0/1 — context contains enough info to answer
  3. Saves all results to results/rag_quality_eval.csv

Usage:
    PYTHONPATH=. python evaluation/eval_rag_quality.py \
        --queries data/eval_rag_queries.csv \
        --config config/rag.yaml \
        --index-dir results/indexes \
        --output results/rag_quality_eval.csv

Requirements:
    OPENAI_API_KEY must be set (used both for RAG and for the judge).
"""

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from src.rag import RAGPipeline, RAGConfig, RAGResponse
from src.rag.context_builder import ContextConfig
from src.rag.llm_client import LLMConfig, LLMProvider
from src.rag.prompts import create_faithfulness_check_prompt, PromptType
from src.retrieval.hybrid_search import HybridConfig, FusionMethod
from src.utils.config import load_yaml_config

NO_INFO_PHRASES = (
    "no se encontró información relevante en la base de conocimiento",
    "no relevant information was found in the knowledge base",
)


def is_no_info(answer: str) -> bool:
    """True if the answer is a clean abstention in either supported language."""
    if not isinstance(answer, str):
        return False
    lo = answer.lower()
    return any(p in lo for p in NO_INFO_PHRASES)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def bootstrap_ci(
    values: pd.Series,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
) -> Tuple[float, float, float]:
    """Return (mean, lower_ci, upper_ci) via percentile bootstrap."""
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = rng.choice(arr, size=(n_bootstrap, len(arr)), replace=True).mean(axis=1)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(arr.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Judge prompts — adapted from RAGAS (Es et al., EACL 2024)
# ---------------------------------------------------------------------------

# Faithfulness: decompose the answer into atomic claims, verify each against
# the context only.  Score = verified_claims / total_claims (mapped to 0/1
# binary here for comparability with original metric).
FAITHFULNESS_PROMPT = """\
You are a strict factual evaluator following the RAGAS faithfulness metric.

Step 1 — identify every factual claim made in the Answer.
Step 2 — for each claim, check whether it can be directly inferred from the
Context. A claim is faithful if (and only if) the Context supports it.
Step 3 — score = 1 if ALL claims are supported by the Context; score = 0 if
ANY claim is not supported (i.e. the answer hallucinated information).

Context:
{context}

Question: {query}

Answer: {answer}

Reply with a JSON object and NOTHING else:
{{"score": 0 or 1, "reason": "cite the first unsupported claim, or 'all claims supported'"}}"""

# Answer Relevance: based on RAGAS — does the answer directly address the
# intent of the question?  Uses a 1-5 scale with explicit anchors.
RELEVANCE_PROMPT = """\
You are an expert evaluator following the RAGAS answer-relevance metric.
Rate how completely and directly the Answer addresses the Question.

Scoring rubric:
  1 — completely off-topic or empty
  2 — touches the topic but misses the core intent
  3 — partially answers; key aspects missing
  4 — answers the question; minor omissions
  5 — fully and directly answers the question with no irrelevant content

Question: {query}

Answer: {answer}

Reply with a JSON object and NOTHING else:
{{"score": 1|2|3|4|5, "reason": "one sentence referencing the rubric"}}"""

# Context Precision: based on RAGAS — is the retrieved context actually useful
# for answering the question?
CONTEXT_PRECISION_PROMPT = """\
You are an expert evaluator following the RAGAS context-precision metric.
Decide whether the provided Context contains information that is necessary
and sufficient to answer the Question correctly.

IMPORTANT: The Context may be in Spanish while the Question is in English,
or vice versa. Evaluate the SEMANTIC CONTENT of the context — do not penalise
for language mismatch. If the context discusses the same topic in another
language and contains the relevant information, score it as 1.

score=1 : the Context contains the key information needed to answer correctly
          (even if phrased differently, in a different language, or indirectly).
score=0 : the Context is entirely off-topic or fundamentally lacks the
          information required (not merely incomplete or in a different language).

Context:
{context}

Question: {query}

Reply with a JSON object and NOTHING else:
{{"score": 0 or 1, "reason": "one sentence"}}"""


# ---------------------------------------------------------------------------
# Judge helper
# ---------------------------------------------------------------------------

def call_judge(
    client: OpenAI,
    prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    retries: int = 3,
) -> dict:
    """Call LLM judge and parse JSON response."""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=150,
            )
            text = resp.choices[0].message.content.strip()
            # Extract JSON even if there's surrounding text
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                return json.loads(m.group())
        except Exception as e:
            if attempt == retries - 1:
                logger.warning("Judge call failed after %d retries: %s", retries, e)
    return {"score": None, "reason": "evaluation failed"}


# ---------------------------------------------------------------------------
# RAG pipeline setup
# ---------------------------------------------------------------------------

def build_pipeline(
    config_path: Path,
    index_dir: Path,
    gen_temperature: float | None = None,
    gen_provider: str | None = None,
    gen_model: str | None = None,
) -> RAGPipeline:
    cfg = load_yaml_config(config_path)

    hybrid_config = HybridConfig(
        top_k=cfg.get("search", {}).get("top_k", 10),
        sources=cfg.get("search", {}).get("sources", ["docs", "tickets"]),
        fusion_method=FusionMethod(cfg.get("search", {}).get("fusion_method", "rrf")),
        dense_weight=cfg.get("search", {}).get("dense_weight", 0.7),
        sparse_weight=cfg.get("search", {}).get("sparse_weight", 0.3),
    )
    cfg_temp = cfg.get("llm", {}).get("temperature", 0.1)
    effective_temp = gen_temperature if gen_temperature is not None else cfg_temp
    effective_provider = gen_provider or cfg.get("llm", {}).get("provider", "openai")
    effective_model = gen_model or cfg.get("llm", {}).get("model", "gpt-4o-mini")
    llm_config = LLMConfig(
        provider=LLMProvider(effective_provider),
        model=effective_model,
        temperature=effective_temp,
        max_tokens=cfg.get("llm", {}).get("max_tokens", 1000),
    )
    ctx_cfg = cfg.get("context", {})
    context_config = ContextConfig(
        max_chunks=ctx_cfg.get("max_chunks", 5),
        max_chars_per_chunk=ctx_cfg.get("max_chars_per_chunk", 500),
        include_metadata=ctx_cfg.get("include_metadata", True),
        include_scores=ctx_cfg.get("include_scores", False),
        separator=ctx_cfg.get("separator", "\n\n---\n\n"),
        add_chunk_numbers=ctx_cfg.get("add_chunk_numbers", True),
    )
    rag_config = RAGConfig(
        hybrid_config=hybrid_config,
        llm_config=llm_config,
        context_config=context_config,
    )
    pipeline = RAGPipeline(rag_config)
    pipeline.load_indexes(index_dir)
    return pipeline


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    queries_path: Path,
    config_path: Path,
    index_dir: Path,
    output_path: Path,
    max_context_chars: int = 3000,
    gen_temperature: float = 0.0,
    gen_prompt: str = "default",
    gen_provider: str = "openai",
    gen_model: str = "gpt-4o-mini",
    judge_model: str = "gpt-4o-mini",
    judge_temperature: float = 0.0,
) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    judge_client = OpenAI(api_key=api_key)

    queries_df = pd.read_csv(queries_path)
    if "query" not in queries_df.columns:
        raise ValueError("queries CSV must have a 'query' column")

    force_prompt_type = PromptType.RESTRICTIVE if gen_prompt == "restrictive" else None

    print(f"Loaded {len(queries_df)} queries from {queries_path}")
    print(f"[CONFIG] gen_provider={gen_provider}  gen_model={gen_model}")
    print(
        f"[CONFIG] gen_prompt={gen_prompt}  gen_temperature={gen_temperature}"
        f"  judge_model={judge_model}  judge_temperature={judge_temperature}"
    )
    print("Building RAG pipeline...")
    pipeline = build_pipeline(
        config_path, index_dir,
        gen_temperature=gen_temperature,
        gen_provider=gen_provider,
        gen_model=gen_model,
    )

    rows = []
    for i, row in queries_df.iterrows():
        query = row["query"]
        category = row.get("category", "general")
        language = row.get("language", "es")

        print(f"  [{i+1}/{len(queries_df)}] {query[:60]}...", end="", flush=True)

        # --- Run RAG pipeline ---
        t0 = time.time()
        try:
            response: RAGResponse = pipeline.query(query, prompt_type=force_prompt_type)
        except Exception as e:
            print(f" ERROR: {e}")
            rows.append({
                "query": query, "category": category, "language": language,
                "answer": None, "answer_length": 0, "num_chunks": 0,
                "num_citations": 0, "rag_latency_ms": None,
                "no_info_response": None,
                "faithfulness": None, "faithfulness_reason": str(e),
                "answer_relevance": None, "relevance_reason": str(e),
                "context_precision": None, "precision_reason": str(e),
                "prompt_type": None,
            })
            continue

        rag_latency_ms = (time.time() - t0) * 1000
        answer = response.answer
        context = response.context[:max_context_chars]  # Truncate for judge prompt
        no_info = is_no_info(answer)

        # --- LLM-as-judge ---
        faith_result = call_judge(
            judge_client,
            FAITHFULNESS_PROMPT.format(context=context, query=query, answer=answer),
            model=judge_model,
            temperature=judge_temperature,
        )
        relevance_result = call_judge(
            judge_client,
            RELEVANCE_PROMPT.format(query=query, answer=answer),
            model=judge_model,
            temperature=judge_temperature,
        )
        precision_result = call_judge(
            judge_client,
            CONTEXT_PRECISION_PROMPT.format(context=context, query=query),
            model=judge_model,
            temperature=judge_temperature,
        )

        faith_score = faith_result.get("score")
        rel_score = relevance_result.get("score")
        prec_score = precision_result.get("score")
        no_info_tag = " [NO_INFO]" if no_info else ""

        print(f" faith={faith_score} rel={rel_score} prec={prec_score} ({rag_latency_ms:.0f}ms){no_info_tag}")

        rows.append({
            "query": query,
            "category": category,
            "language": language,
            "answer": answer,
            "retrieved_context": context,
            "answer_length": len(answer),
            "num_chunks": response.num_chunks_used,
            "num_citations": len(response.citations or []),
            "rag_latency_ms": round(rag_latency_ms, 1),
            "no_info_response": int(no_info),
            "faithfulness": faith_score,
            "faithfulness_reason": faith_result.get("reason", ""),
            "answer_relevance": rel_score,
            "relevance_reason": relevance_result.get("reason", ""),
            "context_precision": prec_score,
            "precision_reason": precision_result.get("reason", ""),
            "prompt_type": response.prompt_type.value if response.prompt_type else None,
        })

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nResults saved → {output_path}")

    # Summary with bootstrap 95% CI (important given small n)
    n = len(df)
    faith_m, faith_lo, faith_hi = bootstrap_ci(df["faithfulness"])
    rel_m, rel_lo, rel_hi       = bootstrap_ci(df["answer_relevance"])
    prec_m, prec_lo, prec_hi    = bootstrap_ci(df["context_precision"])
    lat_mean = df["rag_latency_ms"].dropna().mean()
    no_info_count = int(df["no_info_response"].sum()) if "no_info_response" in df.columns else 0

    # Behavior metrics — interpretation depends on whether this set is in-scope
    # (grounded) or out-of-scope (robustness):
    #   - On grounded set: abstention = false negative; you want it LOW.
    #   - On OOD set:      abstention = correct; you want it HIGH.
    abstention_rate = no_info_count / n if n else float("nan")
    false_answer_rate = 1.0 - abstention_rate if n else float("nan")

    print("\n" + "=" * 65)
    print("RAG QUALITY EVALUATION SUMMARY  (RAGAS-adapted, Es et al. EACL 2024)")
    print("=" * 65)
    print(f"  Queries evaluated  : {n}  {'(bootstrap CI may be wide — aim for ≥50)' if n < 50 else ''}")
    print(f"  Faithfulness       : {faith_m:.3f}  [95% CI {faith_lo:.3f}–{faith_hi:.3f}]  (0/1)")
    print(f"  Answer Relevance   : {rel_m:.2f}   [95% CI {rel_lo:.2f}–{rel_hi:.2f}]  (1–5)")
    print(f"  Context Precision  : {prec_m:.3f}  [95% CI {prec_lo:.3f}–{prec_hi:.3f}]  (0/1)")
    print(f"  Avg RAG latency    : {lat_mean:.0f} ms")
    print(f"  Abstention rate    : {abstention_rate:.3f}  ({no_info_count}/{n})  "
          f"[good ↑ on OOD set, bad ↑ on grounded set]")
    print(f"  False-answer rate  : {false_answer_rate:.3f}  "
          f"({n - no_info_count}/{n})  [model produced claims; only meaningful on OOD set]")
    print()

    # By category
    if "category" in df.columns:
        print("By category:")
        for cat, g in df.groupby("category"):
            print(f"  {cat:<16}  faith={g['faithfulness'].mean():.2f}  "
                  f"rel={g['answer_relevance'].mean():.2f}  "
                  f"prec={g['context_precision'].mean():.2f}")

    # By language
    if "language" in df.columns:
        print("\nBy language:")
        for lang, g in df.groupby("language"):
            print(f"  {lang}  faith={g['faithfulness'].mean():.2f}  "
                  f"rel={g['answer_relevance'].mean():.2f}  "
                  f"prec={g['context_precision'].mean():.2f}")
    print("=" * 55)


def main():
    parser = argparse.ArgumentParser(description="LLM-as-judge RAG quality evaluation")
    parser.add_argument("--queries", type=Path, default=Path("data/eval_rag_queries.csv"))
    parser.add_argument("--config", type=Path, default=Path("config/rag.yaml"))
    parser.add_argument("--index-dir", type=Path, default=Path("results/indexes"))
    parser.add_argument("--output", type=Path, default=Path("results/rag_quality_eval.csv"))
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=8000,
        help="Truncate context sent to judge (default 8000 chars). "
             "Should be ≥ context_config.max_chunks * max_chars_per_chunk so the judge "
             "sees the same context the generator did.",
    )
    parser.add_argument(
        "--gen-temperature",
        type=float,
        default=0.0,
        help="Temperature for the RAG generative LLM (default 0.0 for reproducibility)",
    )
    parser.add_argument(
        "--gen-prompt",
        choices=["default", "restrictive"],
        default="default",
        help="Generation prompt variant: 'default' uses auto-selected template; "
             "'restrictive' forces literal-only answers",
    )
    parser.add_argument(
        "--gen-provider",
        choices=["openai", "anthropic"],
        default="openai",
        help="LLM provider for generation (default: openai)",
    )
    parser.add_argument(
        "--gen-model",
        type=str,
        default="gpt-4o-mini",
        help="Model name for generation (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--judge-model",
        choices=["gpt-4o-mini", "gpt-4o"],
        default="gpt-4o-mini",
        help="LLM used as judge (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--judge-temperature",
        type=float,
        default=0.0,
        help="Temperature for judge LLM (default 0.0)",
    )
    args = parser.parse_args()
    evaluate(
        queries_path=args.queries,
        config_path=args.config,
        index_dir=args.index_dir,
        output_path=args.output,
        max_context_chars=args.max_context_chars,
        gen_temperature=args.gen_temperature,
        gen_prompt=args.gen_prompt,
        gen_provider=args.gen_provider,
        gen_model=args.gen_model,
        judge_model=args.judge_model,
        judge_temperature=args.judge_temperature,
    )


if __name__ == "__main__":
    main()
