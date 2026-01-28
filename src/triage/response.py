"""
Response data structures for ticket triage system.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict
import pandas as pd


@dataclass
class PriorityPrediction:
    """Priority prediction result."""
    label: str
    confidence: float
    top_k: List[Dict[str, float]]  # [{"label": "high", "p": 0.85}, ...]

    def __str__(self) -> str:
        emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(self.label.lower(), "⚪")
        return f"{emoji} {self.label.upper()} ({self.confidence:.1%})"


@dataclass
class EscalationPrediction:
    """Escalation prediction result."""
    should_escalate: bool
    escalate_to_team: str
    confidence: float
    p_escalate: float  # Probability of escalation
    top_k_teams: List[Dict[str, float]]  # Top team predictions

    def __str__(self) -> str:
        if not self.should_escalate:
            return f"✓ NO ESCALATION NEEDED ({self.confidence:.1%})"
        emoji = "⬆️"
        return f"{emoji} ESCALATE to {self.escalate_to_team} ({self.confidence:.1%})"


@dataclass
class TriageResult:
    """
    Complete ticket triage result combining ML predictions and RAG analysis.
    """
    # Input
    summary: str
    description: str

    # ML Predictions
    priority: PriorityPrediction
    escalation: EscalationPrediction

    # RAG Context
    similar_tickets: Optional[pd.DataFrame] = None  # Can include tickets, docs, comments
    num_similar_tickets: int = 0
    similar_tickets_data: List[Dict[str, object]] = field(default_factory=list)

    # LLM Analysis
    reasoning: Optional[str] = None
    validation: Optional[str] = None  # LLM's validation of ML predictions
    recommended_actions: Optional[List[str]] = None

    # Metadata
    processing_time_ms: Optional[float] = None
    phases: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "summary": self.summary,
            "description": self.description,
            "priority": {
                "label": self.priority.label,
                "confidence": self.priority.confidence,
                "top_k": self.priority.top_k,
            },
            "escalation": {
                "should_escalate": self.escalation.should_escalate,
                "team": self.escalation.escalate_to_team,
                "confidence": self.escalation.confidence,
                "p_escalate": self.escalation.p_escalate,
                "top_k_teams": self.escalation.top_k_teams,
            },
            "num_similar_tickets": self.num_similar_tickets,
            "similar_tickets_data": self.similar_tickets_data,
            "reasoning": self.reasoning,
            "validation": self.validation,
            "recommended_actions": self.recommended_actions,
            "processing_time_ms": self.processing_time_ms,
            "phases": self.phases,
        }

    def format_output(self, include_similar: bool = True, include_reasoning: bool = True) -> str:
        """
        Format triage result as human-readable text.

        Args:
            include_similar: Include similar tickets section
            include_reasoning: Include LLM reasoning section

        Returns:
            Formatted output string
        """
        lines = []
        lines.append("=" * 80)
        lines.append("TICKET TRIAGE ANALYSIS")
        lines.append("=" * 80)

        # Ticket info
        lines.append(f"\nSUMMARY: {self.summary}")
        if self.description:
            desc_preview = self.description[:100] + "..." if len(self.description) > 100 else self.description
            lines.append(f"DESCRIPTION: {desc_preview}")

        # Predictions
        lines.append(f"\n{'PREDICTIONS':<20}")
        lines.append(f"  Priority:   {self.priority}")
        lines.append(f"  Escalation: {self.escalation}")

        # Priority top-k
        if self.priority.top_k:
            lines.append(f"\n  Priority breakdown:")
            for item in self.priority.top_k[:3]:
                label = item['label']
                p = item['p']
                bar = "█" * int(p * 20)
                lines.append(f"    {label:<8s} {bar} {p:.1%}")

        # Escalation top-k
        if self.escalation.should_escalate and self.escalation.top_k_teams:
            lines.append(f"\n  Team recommendations:")
            for item in self.escalation.top_k_teams[:3]:
                label = item['label']
                p = item['p']
                bar = "█" * int(p * 20)
                lines.append(f"    {label:<15s} {bar} {p:.1%}")

        # Similar content (tickets, docs, comments)
        if include_similar and self.similar_tickets is not None and len(self.similar_tickets) > 0:
            lines.append(f"\n{'SIMILAR CONTENT':<20} (Found {self.num_similar_tickets})")
            for idx, row in self.similar_tickets.head(5).iterrows():
                source = row.get('source', 'unknown')
                score = row.get('score', 0)

                # Get text content - different sources use different column names
                # Try all possible text column names used by different sources:
                # - tickets: full_narrative
                # - docs: clean_text
                # - comments: body_clean
                # - generic: chunk_text, text
                chunk = row.get('full_narrative',  # tickets
                        row.get('clean_text',      # docs
                        row.get('body_clean',      # comments
                        row.get('chunk_text',      # generic
                        row.get('text', '')))))    # fallback

                if not chunk or (isinstance(chunk, float) and pd.isna(chunk)):
                    chunk = '[No text available]'

                preview = str(chunk)[:80] + "..." if len(str(chunk)) > 80 else str(chunk)

                # Format based on source type
                if source == 'tickets':
                    # Tickets use 'id' column, not 'ticket_id'
                    ticket_id = row.get('id', row.get('ticket_id', 'N/A'))
                    score_str = f"{score:.3f}" if pd.notna(score) else "N/A"
                    lines.append(f"  [{idx+1}] Ticket {ticket_id} (score: {score_str})")
                elif source == 'docs':
                    doc_id = row.get('doc_id', 'N/A')
                    page = row.get('page_index', 'N/A')
                    score_str = f"{score:.3f}" if pd.notna(score) else "N/A"
                    lines.append(f"  [{idx+1}] Doc {doc_id} p{page} (score: {score_str})")
                elif source == 'comments':
                    comment_id = row.get('comment_id', 'N/A')
                    ticket_id = row.get('ticket_id', 'N/A')
                    score_str = f"{score:.3f}" if pd.notna(score) else "N/A"
                    lines.append(f"  [{idx+1}] Comment {comment_id} on Ticket {ticket_id} (score: {score_str})")
                else:
                    score_str = f"{score:.3f}" if pd.notna(score) else "N/A"
                    lines.append(f"  [{idx+1}] {source} (score: {score_str})")

                lines.append(f"      {preview}")

        # LLM Analysis
        if include_reasoning and self.reasoning:
            lines.append(f"\n{'ANALYSIS':<20}")
            lines.append(self.reasoning)

        if self.validation:
            lines.append(f"\n{'VALIDATION':<20}")
            lines.append(self.validation)

        if self.recommended_actions:
            lines.append(f"\n{'RECOMMENDED ACTIONS':<20}")
            for i, action in enumerate(self.recommended_actions, 1):
                lines.append(f"  {i}. {action}")

        # Footer
        if self.processing_time_ms:
            lines.append(f"\nProcessing time: {self.processing_time_ms:.0f}ms")

        lines.append("=" * 80)

        return "\n".join(lines)
