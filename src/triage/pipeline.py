"""
Integrated Ticket Triage System

Main pipeline combining ML predictions (priority + escalation) with RAG context
for comprehensive ticket triage analysis.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.rag import RAGPipeline, RAGConfig
from src.utils.anonymizer import Anonymizer
from .models import (
    PriorityPredictor,
    EscalationPredictor,
    build_predictor_text,
    find_latest_model,
)
from .response import TriageResult, PriorityPrediction, EscalationPrediction
from .prompts import (
    create_triage_analysis_prompt,
    format_similar_tickets_context,
    parse_triage_json,
    TriageAnalysisOutput,
)


logger = logging.getLogger(__name__)


@dataclass
class TriageConfig:
    """Configuration for ticket triage system."""

    # Model directories
    priority_model_dir: Optional[Path] = None
    escalation_model_dir: Optional[Path] = None

    # RAG configuration
    rag_config: Optional[RAGConfig] = None

    # Retrieval settings
    retrieve_similar_tickets: bool = True
    num_similar_tickets: int = 5

    # Analysis settings
    include_llm_analysis: bool = True  # Whether to generate LLM reasoning
    extract_actions: bool = True  # Extract recommended actions from LLM response

    # Performance settings
    priority_top_k: int = 4
    escalation_top_k: int = 5


class TicketTriageSystem:
    """
    Complete ticket triage system integrating:
    - Priority prediction (ML)
    - Escalation prediction (ML)
    - RAG-based similar ticket retrieval
    - LLM analysis and validation

    This is the main "Option 4" implementation providing a clean API
    for ticket triage that combines all three systems.
    """

    def __init__(self, config: TriageConfig):
        """
        Initialize triage system.

        Args:
            config: Triage configuration
        """
        self.config = config

        # Initialize ML predictors
        self.priority_predictor: Optional[PriorityPredictor] = None
        self.escalation_predictor: Optional[EscalationPredictor] = None

        # Initialize RAG pipeline
        self.rag_pipeline: Optional[RAGPipeline] = None

        # PII anonymizer for LLM prompts
        self._anonymizer = Anonymizer()

        logger.info("Ticket Triage System initialized")

    def load_models(
        self,
        priority_model_dir: Optional[Path] = None,
        escalation_model_dir: Optional[Path] = None,
        auto_find_latest: bool = True,
    ) -> None:
        """
        Load ML prediction models.

        Args:
            priority_model_dir: Priority model directory (overrides config)
            escalation_model_dir: Escalation model directory (overrides config)
            auto_find_latest: If True, automatically find latest model runs
        """
        # Determine model directories
        priority_dir = priority_model_dir or self.config.priority_model_dir
        escalation_dir = escalation_model_dir or self.config.escalation_model_dir

        # Auto-find latest runs if not specified
        if auto_find_latest:
            if priority_dir is None:
                priority_dir = find_latest_model(Path("results/priority_predictor"))
                if priority_dir:
                    logger.info(f"Auto-found priority model: {priority_dir}")

            if escalation_dir is None:
                escalation_dir = find_latest_model(Path("results/escalation_predictor"))
                if escalation_dir:
                    logger.info(f"Auto-found escalation model: {escalation_dir}")

        # Load models
        if priority_dir:
            logger.info(f"Loading priority predictor from {priority_dir}")
            self.priority_predictor = PriorityPredictor(priority_dir)
        else:
            logger.warning("No priority model loaded")

        if escalation_dir:
            logger.info(f"Loading escalation predictor from {escalation_dir}")
            self.escalation_predictor = EscalationPredictor(escalation_dir)
        else:
            logger.warning("No escalation model loaded")

    def load_rag(
        self,
        rag_config: Optional[RAGConfig] = None,
        index_dir: Path = Path("results/indexes"),
        sources: Optional[list[str]] = None,
        low_memory_mode: bool = False,
    ) -> None:
        """
        Load RAG pipeline and indexes.

        Args:
            rag_config: RAG configuration (overrides config)
            index_dir: Directory containing RAG indexes
            sources: Sources to load (default: ["tickets"])
            low_memory_mode: Enable memory-efficient loading (for systems with <24GB RAM)
        """
        config = rag_config or self.config.rag_config

        if config is None:
            logger.warning("No RAG config provided, RAG features disabled")
            return

        logger.info("Initializing RAG pipeline")
        self.rag_pipeline = RAGPipeline(config)

        # Load indexes - default to tickets only for triage
        sources = sources or ["tickets"]
        logger.info(f"Loading RAG indexes for sources: {sources}")
        self.rag_pipeline.load_indexes(
            index_dir=index_dir,
            sources=sources,
            low_memory_mode=low_memory_mode,
        )

        if len(self.rag_pipeline.search_engine.dense_indexes) == 0:
            logger.warning("No RAG indexes loaded")
        else:
            logger.info(f"RAG pipeline ready with {len(self.rag_pipeline.search_engine.dense_indexes)} sources")

    def analyze_ticket(
        self,
        summary: str,
        description: str = "",
        issue_type: Optional[str] = None,
        project_key: Optional[str] = None,
        include_reasoning: bool = True,
    ) -> TriageResult:
        """
        Perform complete ticket triage analysis.

        This is the main entry point combining:
        1. ML predictions (priority + escalation)
        2. Similar ticket retrieval (RAG)
        3. LLM analysis and validation

        Args:
            summary: Ticket summary (required)
            description: Ticket description (optional)
            issue_type: Issue type for ML features (optional)
            project_key: Project key for ML features (optional)
            include_reasoning: Whether to generate LLM reasoning

        Returns:
            TriageResult with all predictions and analysis
        """
        start_time = time.time()
        phases = []

        # Build text for ML predictors
        predictor_text = build_predictor_text(
            summary=summary,
            description=description,
            issue_type=issue_type,
            project_key=project_key,
        )

        # Step 1: ML Predictions (fast, ~50ms)
        logger.info("Running ML predictions")
        t0 = time.time()
        priority_result = self._predict_priority(predictor_text)
        escalation_result = self._predict_escalation(predictor_text)
        phases.append({"name": "ml_predictions", "label": "Running ML predictions", "time_ms": (time.time() - t0) * 1000})

        # Step 2: Retrieve similar tickets (optional, ~200ms)
        similar_tickets = None
        num_similar = 0

        if self.config.retrieve_similar_tickets and self.rag_pipeline is not None:
            logger.info("Retrieving similar tickets")
            t0 = time.time()
            similar_tickets = self._retrieve_similar_tickets(
                predictor_text,
                top_k=self.config.num_similar_tickets
            )
            num_similar = len(similar_tickets) if similar_tickets is not None else 0
            logger.info(f"Found {num_similar} similar tickets")
            phases.append({"name": "similar_tickets", "label": "Searching similar tickets", "time_ms": (time.time() - t0) * 1000})

        # Step 3: LLM Analysis (optional, ~1-2s)
        reasoning = None
        validation = None
        actions = None

        if include_reasoning and self.config.include_llm_analysis and self.rag_pipeline is not None:
            logger.info("Generating LLM analysis")
            t0 = time.time()
            reasoning, actions = self._generate_analysis(
                summary=summary,
                description=description,
                priority_result=priority_result,
                escalation_result=escalation_result,
                similar_tickets=similar_tickets,
            )
            phases.append({"name": "llm_analysis", "label": "Generating AI analysis", "time_ms": (time.time() - t0) * 1000})

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000  # ms

        # Serialize similar tickets for API consumers
        similar_tickets_data = self._serialize_similar_tickets(similar_tickets)

        # Build result
        result = TriageResult(
            summary=summary,
            description=description,
            priority=priority_result,
            escalation=escalation_result,
            similar_tickets=similar_tickets,
            num_similar_tickets=num_similar,
            similar_tickets_data=similar_tickets_data,
            reasoning=reasoning,
            validation=validation,
            recommended_actions=actions,
            processing_time_ms=processing_time,
            phases=phases,
        )

        logger.info(f"Triage analysis complete in {processing_time:.0f}ms")
        return result

    def _predict_priority(self, text: str) -> PriorityPrediction:
        """Run priority prediction."""
        if self.priority_predictor is None:
            logger.warning("Priority predictor not loaded, returning default")
            return PriorityPrediction(
                label="medium",
                confidence=0.33,
                top_k=[{"label": "medium", "p": 0.33}],
            )

        result = self.priority_predictor.predict(text, top_k=self.config.priority_top_k)

        return PriorityPrediction(
            label=result["predicted_priority"],
            confidence=result["p_priority"],
            top_k=result["top_k"],
        )

    def _predict_escalation(self, text: str) -> EscalationPrediction:
        """Run escalation prediction."""
        if self.escalation_predictor is None:
            logger.warning("Escalation predictor not loaded, returning default")
            return EscalationPrediction(
                should_escalate=False,
                escalate_to_team="not_escalated",
                confidence=0.5,
                p_escalate=0.5,
                top_k_teams=[],
            )

        result = self.escalation_predictor.predict(text, top_k=self.config.escalation_top_k)

        return EscalationPrediction(
            should_escalate=result["will_escalate"],
            escalate_to_team=result["predicted_team"],
            confidence=result["p_team"],
            p_escalate=result["p_escalate"],
            top_k_teams=result["top_k"],
        )

    def _retrieve_similar_tickets(self, query: str, top_k: int = 5):
        """Retrieve similar content using RAG (tickets, docs, comments)."""
        if self.rag_pipeline is None:
            return None

        try:
            # Use sources configured in RAG pipeline
            results = self.rag_pipeline.get_retrieval_only(
                query=query,
                top_k=top_k,
                sources=None,  # Uses default sources from config
            )
            return results if len(results) > 0 else None
        except Exception as e:
            logger.error(f"Error retrieving similar content: {e}")
            return None

    @staticmethod
    def _serialize_similar_tickets(df) -> list[dict]:
        """Convert similar-tickets DataFrame to a JSON-safe list of dicts."""
        if df is None or len(df) == 0:
            return []

        import math

        items = []
        for _, row in df.iterrows():
            text = row.get('full_narrative',
                   row.get('clean_text',
                   row.get('body_clean',
                   row.get('chunk_text',
                   row.get('text', '')))))
            if not text or (isinstance(text, float) and text != text):
                text = ''

            raw_score = row.get('score', 0)
            score = 0.0 if (isinstance(raw_score, float) and math.isnan(raw_score)) else float(raw_score)

            raw_priority = row.get('priority_name', None)
            priority = None if (raw_priority is None or (isinstance(raw_priority, float) and math.isnan(raw_priority))) else str(raw_priority)

            raw_status = row.get('status_name', None)
            status = None if (raw_status is None or (isinstance(raw_status, float) and math.isnan(raw_status))) else str(raw_status)

            # Handle NaN values for id
            raw_id = row.get('id', row.get('ticket_id', row.get('doc_id', 'N/A')))
            ticket_id = 'N/A' if (raw_id is None or (isinstance(raw_id, float) and math.isnan(raw_id))) else str(raw_id)

            items.append({
                "id": ticket_id,
                "score": score,
                "text_preview": str(text)[:200],
                "priority": priority,
                "status": status,
            })
        return items

    def _generate_analysis(
        self,
        summary: str,
        description: str,
        priority_result: PriorityPrediction,
        escalation_result: EscalationPrediction,
        similar_tickets,
    ) -> tuple[str, Optional[list[str]]]:
        """Generate LLM analysis and extract actions using structured JSON output."""
        if self.rag_pipeline is None:
            return "LLM analysis not available (RAG pipeline not loaded)", None

        # Anonymize PII before sending to LLM
        anon_summary = self._anonymizer.anonymize(summary)
        anon_description = self._anonymizer.anonymize(description)

        # Format similar tickets context with injection defense
        similar_context = None
        if similar_tickets is not None:
            similar_context = format_similar_tickets_context(
                similar_tickets,
                max_tickets=3,  # Use top 3 for LLM context
                max_chunk_length=350,  # More context for better analysis
                anonymizer=self._anonymizer,
            )

        # Create prompt (now expects JSON response)
        prompt = create_triage_analysis_prompt(
            summary=anon_summary,
            description=anon_description,
            priority_pred=priority_result.label,
            priority_confidence=priority_result.confidence,
            escalation_team=escalation_result.escalate_to_team,
            escalation_confidence=escalation_result.confidence,
            should_escalate=escalation_result.should_escalate,
            similar_tickets_context=similar_context,
        )

        # Generate response
        try:
            response = self.rag_pipeline.llm_client.generate(prompt)

            # Parse JSON response (robust, never raises)
            parsed: TriageAnalysisOutput = parse_triage_json(response)

            # Build human-readable reasoning from parsed output
            reasoning = self._build_reasoning_from_parsed(parsed)

            # Extract actions from parsed output
            actions = None
            if self.config.extract_actions:
                actions = parsed.recommended_actions if parsed.recommended_actions else None

            return reasoning, actions

        except Exception as e:
            logger.error(f"Error generating LLM analysis: {e}")
            return f"Error generating analysis: {e}", None

    def _build_reasoning_from_parsed(self, parsed: TriageAnalysisOutput) -> str:
        """Build human-readable reasoning from parsed JSON output."""
        parts = []

        # Add human summary first (in ticket language)
        if parsed.human_summary:
            parts.append(parsed.human_summary)

        # Add priority reasoning
        if parsed.priority_reason:
            priority_label = "Priority" if parsed.language == "en" else "Prioridad"
            agree_text = ("Agree" if parsed.language == "en" else "De acuerdo") if parsed.agree_priority else ("Disagree" if parsed.language == "en" else "En desacuerdo")
            parts.append(f"\n**{priority_label}** ({agree_text}): {parsed.priority_reason}")

        # Add escalation reasoning
        if parsed.escalation_reason:
            escalation_label = "Escalation" if parsed.language == "en" else "Escalación"
            agree_text = ("Agree" if parsed.language == "en" else "De acuerdo") if parsed.agree_escalation else ("Disagree" if parsed.language == "en" else "En desacuerdo")
            parts.append(f"\n**{escalation_label}** ({agree_text}): {parsed.escalation_reason}")

        # Add missing info questions if any
        if parsed.missing_info_questions:
            questions_label = "Missing Information" if parsed.language == "en" else "Información Faltante"
            questions_text = "\n".join(f"- {q}" for q in parsed.missing_info_questions)
            parts.append(f"\n**{questions_label}:**\n{questions_text}")

        return "\n".join(parts) if parts else "Analysis completed."

    def get_model_metrics(self) -> dict:
        """
        Get training metrics from loaded models.

        Returns:
            Dictionary with priority and escalation model metrics
        """
        metrics = {}

        if self.priority_predictor:
            metrics["priority"] = self.priority_predictor.get_metrics()

        if self.escalation_predictor:
            metrics["escalation"] = self.escalation_predictor.get_metrics()

        return metrics
