"""
Triage-specific prompts for LLM analysis.

These prompts combine ML predictions with RAG context to provide
comprehensive ticket triage analysis.
"""

from typing import Optional
import pandas as pd


def create_triage_analysis_prompt(
    summary: str,
    description: str,
    priority_pred: str,
    priority_confidence: float,
    escalation_team: str,
    escalation_confidence: float,
    should_escalate: bool,
    similar_tickets_context: Optional[str] = None,
) -> str:
    """
    Create prompt for comprehensive triage analysis.

    Args:
        summary: Ticket summary
        description: Ticket description
        priority_pred: Predicted priority (high/medium/low)
        priority_confidence: Priority prediction confidence
        escalation_team: Predicted team or "not_escalated"
        escalation_confidence: Escalation confidence
        should_escalate: Whether to escalate
        similar_tickets_context: Context from similar tickets (optional)

    Returns:
        Formatted prompt for LLM
    """
    prompt = f"""You are a technical support triage assistant. Analyze this support ticket and provide comprehensive triage guidance.

IMPORTANT: Respond in the SAME LANGUAGE as the ticket. If the ticket is in Spanish, respond completely in Spanish. If in English, respond in English.

TICKET INFORMATION:
Summary: {summary}
Description: {description}

ML PREDICTIONS:
• Priority: {priority_pred.upper()} (confidence: {priority_confidence:.1%})
• Escalation: {"YES - to " + escalation_team if should_escalate else "NO"} (confidence: {escalation_confidence:.1%})
"""

    if similar_tickets_context:
        prompt += f"""
SIMILAR HISTORICAL TICKETS:
{similar_tickets_context}
"""

    prompt += """
YOUR TASK:
Provide a concise triage analysis that includes:

1. VALIDATION: Do you agree with the ML predictions? Why or why not?
2. REASONING: Explain the priority level based on:
   - Urgency and impact
   - Patterns from similar tickets (if available)
   - Technical complexity
3. RECOMMENDED ACTIONS: List 2-4 specific next steps for handling this ticket

Keep your response focused and actionable. Structure it clearly with these three sections.
REMEMBER: Write your entire response in the SAME LANGUAGE as the ticket (Spanish ticket = Spanish response, English ticket = English response).
"""

    return prompt


def create_validation_only_prompt(
    summary: str,
    description: str,
    priority_pred: str,
    priority_confidence: float,
    escalation_team: str,
    should_escalate: bool,
    similar_tickets_context: Optional[str] = None,
) -> str:
    """
    Create prompt for validating ML predictions only (faster).

    Args:
        summary: Ticket summary
        description: Ticket description
        priority_pred: Predicted priority
        priority_confidence: Priority confidence
        escalation_team: Predicted team
        should_escalate: Whether to escalate
        similar_tickets_context: Context from similar tickets (optional)

    Returns:
        Formatted prompt for LLM
    """
    prompt = f"""Validate these ML predictions for a support ticket.

IMPORTANT: Respond in the SAME LANGUAGE as the ticket.

Ticket: {summary}
ML Predictions: Priority={priority_pred.upper()} ({priority_confidence:.1%}), Escalate={"YES to "+escalation_team if should_escalate else "NO"}
"""

    if similar_tickets_context:
        prompt += f"\nSimilar tickets:\n{similar_tickets_context}"

    prompt += "\n\nDo the predictions look reasonable? Reply AGREE or DISAGREE with a brief explanation (1-2 sentences) in the SAME LANGUAGE as the ticket."

    return prompt


def format_similar_tickets_context(similar_tickets: pd.DataFrame, max_tickets: int = 5) -> str:
    """
    Format similar tickets DataFrame into context string for LLM.

    Args:
        similar_tickets: DataFrame with similar ticket results
        max_tickets: Maximum number of tickets to include

    Returns:
        Formatted context string
    """
    if similar_tickets is None or len(similar_tickets) == 0:
        return "No similar historical tickets found."

    lines = []
    for idx, row in similar_tickets.head(max_tickets).iterrows():
        ticket_id = row.get('ticket_id', 'unknown')
        score = row.get('score', 0)
        chunk = row.get('chunk_text', '')

        # Truncate long chunks
        if len(chunk) > 200:
            chunk = chunk[:200] + "..."

        lines.append(f"[{idx+1}] Ticket #{ticket_id} (similarity: {score:.3f})")
        lines.append(f"    {chunk}")

    return "\n".join(lines)


def extract_actions_from_response(llm_response: str) -> list[str]:
    """
    Extract recommended actions from LLM response.

    Looks for numbered lists or bullet points in the actions section.

    Args:
        llm_response: Full LLM response text

    Returns:
        List of action strings
    """
    actions = []

    # Split by lines and look for action items
    lines = llm_response.split('\n')

    in_actions_section = False
    for line in lines:
        line = line.strip()

        # Detect start of actions section
        if 'RECOMMENDED ACTIONS' in line.upper() or 'NEXT STEPS' in line.upper():
            in_actions_section = True
            continue

        # Stop at next section header
        if in_actions_section and line.isupper() and len(line) > 3:
            break

        # Extract action items
        if in_actions_section and line:
            # Remove numbering/bullets
            cleaned = line.lstrip('0123456789.-•*) \t')
            if cleaned and len(cleaned) > 10:  # Ignore very short lines
                actions.append(cleaned)

    return actions


def create_quick_summary_prompt(
    summary: str,
    priority_pred: str,
    escalation_team: str,
    should_escalate: bool,
) -> str:
    """
    Create prompt for quick one-line summary (for batch processing).

    Args:
        summary: Ticket summary
        priority_pred: Predicted priority
        escalation_team: Predicted team
        should_escalate: Whether to escalate

    Returns:
        Formatted prompt for LLM
    """
    escalation_str = f"escalate to {escalation_team}" if should_escalate else "handle in L1"

    return f"""Summarize this triage decision in one sentence in the SAME LANGUAGE as the ticket:
Ticket: {summary}
Decision: Priority={priority_pred.upper()}, Action={escalation_str}

One sentence summary (in the same language as the ticket):"""
