"""
Ticket Triage System

Integrated system combining RAG, priority prediction, and escalation prediction
for complete ticket triage and analysis.

Features:
- ML-based priority and escalation prediction
- RAG-augmented LLM analysis with grounding rules
- Structured JSON output with injection defense
- Bilingual support (English/Spanish)
"""

from .pipeline import TicketTriageSystem, TriageConfig
from .response import TriageResult, PriorityPrediction, EscalationPrediction
from .models import PriorityPredictor, EscalationPredictor
from .prompts import (
    TriageAnalysisOutput,
    parse_triage_json,
    parse_validation_json,
    create_triage_analysis_prompt,
    create_validation_only_prompt,
    format_similar_tickets_context,
)

__all__ = [
    # Pipeline
    "TicketTriageSystem",
    "TriageConfig",
    # Response types
    "TriageResult",
    "PriorityPrediction",
    "EscalationPrediction",
    # Predictors
    "PriorityPredictor",
    "EscalationPredictor",
    # Prompts and parsing (new)
    "TriageAnalysisOutput",
    "parse_triage_json",
    "parse_validation_json",
    "create_triage_analysis_prompt",
    "create_validation_only_prompt",
    "format_similar_tickets_context",
]
