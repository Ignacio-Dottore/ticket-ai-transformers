#!/usr/bin/env python3
"""
Triage + RAG demo: combine solution (RAG) with team + priority suggestions.

Usage:
  # Single query
  PYTHONPATH=. python scripts/demo_triage_rag.py \
    "No aparece datos en dashboard..." \
    --escalation-model-dir results/escalation_predictor/run_YYYYMMDD_HHMMSS \
    --priority-model-dir results/priority_predictor/run_YYYYMMDD_HHMMSS

  # Interactive mode
  PYTHONPATH=. python scripts/demo_triage_rag.py --interactive
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from src.rag import RAGPipeline, RAGConfig, LLMProvider, PromptType
from src.rag.llm_client import LLMConfig
from src.retrieval.hybrid_search import HybridConfig, FusionMethod


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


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


def _normalize_issue_type(value: str) -> str:
    v = (value or "").strip().lower()
    if not v:
        return ""
    return ISSUE_TYPE_NORMALIZATION.get(v, v)


def _build_text(summary: str, description: str, issue_type: str, project_key: str) -> str:
    parts = [
        (summary or "").strip(),
        (description or "").strip(),
        _normalize_issue_type(issue_type),
        (project_key or "").strip(),
    ]
    return "\n".join([p for p in parts if p])


def _latest_run_dir(base_dir: Path) -> Optional[Path]:
    if not base_dir.exists():
        return None
    runs = sorted(base_dir.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0] if runs else None


def _load_escalation_model(model_dir: Path):
    stage1 = joblib.load(model_dir / "stage1_escalate_vs_not.joblib")
    stage2 = joblib.load(model_dir / "stage2_team.joblib")
    with open(model_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return stage1, stage2, meta


def _load_priority_model(model_dir: Path):
    model = joblib.load(model_dir / "priority_model.joblib")
    with open(model_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def _predict_escalation(text: str, stage1, stage2, meta: dict, top_k: int = 5) -> dict:
    cfg = meta.get("config", {})
    negative_label = cfg.get("negative_label", "not_escalated")
    other_label = cfg.get("other_label", "OTHER")
    esc_threshold = float(cfg.get("escalate_threshold", 0.5))
    team_threshold = float(cfg.get("team_threshold", 0.0))

    p_escalate = float(stage1.predict_proba([text])[0, 1])
    will_escalate = p_escalate >= esc_threshold

    result = {
        "p_escalate": p_escalate,
        "will_escalate": will_escalate,
        "predicted_team": negative_label,
        "p_team": 1.0 - p_escalate,
        "top_k": [],
    }

    if not will_escalate:
        return result

    proba = stage2.predict_proba([text])[0]
    labels = stage2.named_steps["clf"].classes_.tolist()
    order = np.argsort(-proba)[: max(1, top_k)]

    top = []
    for idx in order:
        top.append({"label": labels[idx], "p": float(proba[idx])})

    best_idx = int(order[0])
    best_label = labels[best_idx]
    best_p = float(proba[best_idx])
    if best_p < team_threshold:
        best_label = other_label

    result.update({
        "predicted_team": best_label,
        "p_team": best_p,
        "top_k": top,
    })
    return result


def _predict_priority(text: str, model, meta: dict, top_k: int = 4) -> dict:
    cfg = meta.get("config", {})
    high_threshold = float(cfg.get("high_threshold", 0.0))
    high_fallback = cfg.get("high_fallback", "medium")
    unknown_label = cfg.get("unknown_label", "UNKNOWN")

    proba = model.predict_proba([text])[0]
    labels = model.named_steps["clf"].classes_.tolist()
    order = np.argsort(-proba)[: max(1, top_k)]

    top = []
    for idx in order:
        top.append({"label": labels[idx], "p": float(proba[idx])})

    best_idx = int(order[0])
    best_label = labels[best_idx]
    best_p = float(proba[best_idx])

    if best_label == "high" and "high" in labels and high_threshold > 0.0:
        p_high = float(proba[labels.index("high")])
        if p_high < high_threshold:
            best_label = unknown_label if high_fallback == "unknown" else high_fallback
            if best_label in labels:
                best_p = float(proba[labels.index(best_label)])
            else:
                best_p = p_high

    return {
        "predicted_priority": best_label,
        "p_priority": best_p,
        "top_k": top,
    }


def _print_triage(escalation: dict, priority: dict) -> None:
    print("\n" + "=" * 80)
    print("TRIAGE SUGGESTIONS")
    print("=" * 80)

    print(f"Team: {escalation['predicted_team']}  p_team={escalation['p_team']:.3f}  p_escalate={escalation['p_escalate']:.3f}")
    if escalation["top_k"]:
        print("Team top-k:")
        for item in escalation["top_k"]:
            print(f"  {item['label']:<10s} p={item['p']:.3f}")

    print(f"Priority: {priority['predicted_priority']}  p_priority={priority['p_priority']:.3f}")
    if priority["top_k"]:
        print("Priority top-k:")
        for item in priority["top_k"]:
            print(f"  {item['label']:<8s} p={item['p']:.3f}")


def _display_response(response, show_context: bool = False, show_citations: bool = True):
    print("\n" + "=" * 80)
    print(f"QUESTION: {response.query}")
    print("=" * 80)

    print("\nANSWER:")
    print(response.answer)

    if show_citations and response.citations:
        print("\nSOURCES:")
        for citation in response.citations:
            source_type = citation["source"]
            score = citation.get("score", 0)

            if source_type == "docs":
                print(f"  [{citation['chunk_num']}] Document {citation.get('doc_id')} (Page {citation.get('page_index')}) - Score: {score:.3f}")
            elif source_type == "tickets":
                print(f"  [{citation['chunk_num']}] Ticket {citation.get('ticket_id')} - Score: {score:.3f}")
            elif source_type == "comments":
                print(f"  [{citation['chunk_num']}] Comment {citation.get('comment_id')} on Ticket {citation.get('ticket_id')} - Score: {score:.3f}")

    if show_context:
        print("\nCONTEXT:")
        print(response.context[:500] + "..." if len(response.context) > 500 else response.context)

    print("\n" + "=" * 80)


def _setup_rag(args) -> RAGPipeline:
    from dotenv import load_dotenv
    from src.utils.config import load_yaml_config

    load_dotenv()

    hybrid_config = HybridConfig(
        top_k=args.top_k,
        sources=args.sources,
        fusion_method=FusionMethod(args.fusion),
    )

    api_key = None
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        config_path = Path("config/rag.yaml")
        if config_path.exists():
            cfg = load_yaml_config(config_path)
            api_key = cfg.get("llm", {}).get("api_key")

    llm_config = LLMConfig(
        provider=LLMProvider(args.provider),
        model=args.model,
        temperature=args.temperature,
        streaming=args.stream,
        api_key=api_key,
    )

    rag_config = RAGConfig(
        hybrid_config=hybrid_config,
        llm_config=llm_config,
    )

    pipeline = RAGPipeline(rag_config)
    pipeline.load_indexes(index_dir=args.index_dir, sources=args.sources)
    if len(pipeline.search_engine.dense_indexes) == 0:
        raise RuntimeError("No indexes loaded. Please build indexes first.")
    return pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo triage + RAG for TicketAI")
    parser.add_argument("query", nargs="?", help="Question to ask (omit for interactive mode)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run in interactive mode")

    parser.add_argument("--summary", default="", help="Ticket summary (used for predictors)")
    parser.add_argument("--description", default="", help="Ticket description (used for predictors)")
    parser.add_argument("--issue-type", dest="issue_type", default="", help="Issue type (used for predictors)")
    parser.add_argument("--project-key", dest="project_key", default="", help="Project key (used for predictors)")

    parser.add_argument("--escalation-model-dir", default=None)
    parser.add_argument("--priority-model-dir", default=None)
    parser.add_argument("--escalation-top-k", type=int, default=5)
    parser.add_argument("--priority-top-k", type=int, default=4)

    parser.add_argument("--provider", choices=["openai", "anthropic", "local"], default="openai")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--fusion", choices=["rrf", "weighted", "linear"], default="rrf")
    parser.add_argument("--sources", nargs="+", choices=["docs", "tickets", "comments"], default=["docs", "tickets", "comments"])
    parser.add_argument("--prompt-type", choices=[p.value for p in PromptType], help="Prompt type")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--show-context", action="store_true")
    parser.add_argument("--index-dir", type=Path, default=Path("results/indexes"))

    return parser.parse_args()


def _run_once(query: str, args, pipeline: RAGPipeline, stage1, stage2, esc_meta, pr_model, pr_meta):
    summary = args.summary or query
    description = args.description
    issue_type = args.issue_type
    project_key = args.project_key

    predictor_text = _build_text(summary, description, issue_type, project_key)
    escalation = _predict_escalation(predictor_text, stage1, stage2, esc_meta, top_k=args.escalation_top_k)
    priority = _predict_priority(predictor_text, pr_model, pr_meta, top_k=args.priority_top_k)

    _print_triage(escalation, priority)

    prompt_type = PromptType(args.prompt_type) if args.prompt_type else None
    if args.stream:
        print("\n" + "=" * 80)
        print(f"QUESTION: {query}")
        print("=" * 80)
        print("\nANSWER:")
        for chunk in pipeline.query_stream(
            query=query,
            sources=args.sources,
            prompt_type=prompt_type,
            fusion_method=FusionMethod(args.fusion),
        ):
            print(chunk, end="", flush=True)
        print("\n" + "=" * 80)
    else:
        response = pipeline.query(
            query=query,
            sources=args.sources,
            prompt_type=prompt_type,
            fusion_method=FusionMethod(args.fusion),
        )
        _display_response(response, show_context=args.show_context)


def main() -> None:
    args = parse_args()

    esc_dir = Path(args.escalation_model_dir) if args.escalation_model_dir else _latest_run_dir(Path("results/escalation_predictor"))
    pr_dir = Path(args.priority_model_dir) if args.priority_model_dir else _latest_run_dir(Path("results/priority_predictor"))

    if not esc_dir or not esc_dir.exists():
        raise RuntimeError("Escalation model dir not found. Pass --escalation-model-dir.")
    if not pr_dir or not pr_dir.exists():
        raise RuntimeError("Priority model dir not found. Pass --priority-model-dir.")

    stage1, stage2, esc_meta = _load_escalation_model(esc_dir)
    pr_model, pr_meta = _load_priority_model(pr_dir)

    pipeline = _setup_rag(args)

    if args.interactive or not args.query:
        print("\nInteractive Triage + RAG (type 'quit' to exit)")
        while True:
            try:
                q = input("\nQuestion> ").strip()
                if not q:
                    continue
                if q.lower() in {"quit", "exit"}:
                    break
                _run_once(q, args, pipeline, stage1, stage2, esc_meta, pr_model, pr_meta)
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    else:
        _run_once(args.query, args, pipeline, stage1, stage2, esc_meta, pr_model, pr_meta)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
