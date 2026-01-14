"""
Model loading and prediction utilities for priority and escalation predictors.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.pipeline import Pipeline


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


def normalize_issue_type(value: str) -> str:
    """Normalize issue type to standard format."""
    v = (value or "").strip().lower()
    if not v:
        return ""
    return ISSUE_TYPE_NORMALIZATION.get(v, v)


def build_predictor_text(
    summary: str,
    description: str,
    issue_type: Optional[str] = None,
    project_key: Optional[str] = None,
) -> str:
    """
    Build text input for ML predictors.

    Combines summary, description, issue type, and project key
    in the same format used during training.

    Args:
        summary: Ticket summary
        description: Ticket description
        issue_type: Issue type (optional)
        project_key: Project key (optional)

    Returns:
        Combined text string
    """
    parts = [
        (summary or "").strip(),
        (description or "").strip(),
    ]

    if issue_type:
        parts.append(normalize_issue_type(issue_type))

    if project_key:
        parts.append((project_key or "").strip())

    return "\n".join([p for p in parts if p])


class PriorityPredictor:
    """
    Wrapper for priority prediction model.

    Loads and manages the trained priority classifier.
    """

    def __init__(self, model_dir: Path):
        """
        Initialize priority predictor.

        Args:
            model_dir: Directory containing priority_model.joblib and metadata.json
        """
        self.model_dir = Path(model_dir)
        self.model: Optional[Pipeline] = None
        self.metadata: Optional[dict] = None
        self._load_model()

    def _load_model(self) -> None:
        """Load model and metadata from disk."""
        model_path = self.model_dir / "priority_model.joblib"
        meta_path = self.model_dir / "metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Priority model not found: {model_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Priority metadata not found: {meta_path}")

        logger.info(f"Loading priority model from {self.model_dir}")
        self.model = joblib.load(model_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        logger.info("Priority model loaded successfully")

    def predict(self, text: str, top_k: int = 4) -> Dict:
        """
        Predict priority for given text.

        Args:
            text: Text to classify (combined summary + description + features)
            top_k: Number of top predictions to return

        Returns:
            Dictionary with prediction results:
            {
                "predicted_priority": str,
                "p_priority": float,
                "top_k": [{"label": str, "p": float}, ...]
            }
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        cfg = self.metadata.get("config", {})
        high_threshold = float(cfg.get("high_threshold", 0.0))
        high_fallback = cfg.get("high_fallback", "medium")
        unknown_label = cfg.get("unknown_label", "UNKNOWN")

        # Get probabilities
        proba = self.model.predict_proba([text])[0]
        labels = self.model.named_steps["clf"].classes_.tolist()
        order = np.argsort(-proba)[: max(1, top_k)]

        # Build top-k list
        top = []
        for idx in order:
            top.append({"label": labels[idx], "p": float(proba[idx])})

        # Get best prediction
        best_idx = int(order[0])
        best_label = labels[best_idx]
        best_p = float(proba[best_idx])

        # Apply high threshold if configured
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

    def get_metrics(self) -> Dict:
        """Get training metrics from metadata."""
        if self.metadata is None:
            return {}
        return self.metadata.get("metrics", {})


class EscalationPredictor:
    """
    Wrapper for 2-stage escalation prediction model.

    Stage 1: Escalate vs not_escalated
    Stage 2: Which team (if escalated)
    """

    def __init__(self, model_dir: Path):
        """
        Initialize escalation predictor.

        Args:
            model_dir: Directory containing stage1/stage2 models and metadata.json
        """
        self.model_dir = Path(model_dir)
        self.stage1: Optional[Pipeline] = None
        self.stage2: Optional[Pipeline] = None
        self.metadata: Optional[dict] = None
        self._load_models()

    def _load_models(self) -> None:
        """Load both stage models and metadata from disk."""
        stage1_path = self.model_dir / "stage1_escalate_vs_not.joblib"
        stage2_path = self.model_dir / "stage2_team.joblib"
        meta_path = self.model_dir / "metadata.json"

        if not stage1_path.exists():
            raise FileNotFoundError(f"Stage 1 model not found: {stage1_path}")
        if not stage2_path.exists():
            raise FileNotFoundError(f"Stage 2 model not found: {stage2_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Escalation metadata not found: {meta_path}")

        logger.info(f"Loading escalation models from {self.model_dir}")
        self.stage1 = joblib.load(stage1_path)
        self.stage2 = joblib.load(stage2_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        logger.info("Escalation models loaded successfully")

    def predict(self, text: str, top_k: int = 5) -> Dict:
        """
        Predict escalation decision and team.

        Args:
            text: Text to classify (combined summary + description + features)
            top_k: Number of top team predictions to return

        Returns:
            Dictionary with prediction results:
            {
                "p_escalate": float,
                "will_escalate": bool,
                "predicted_team": str,
                "p_team": float,
                "top_k": [{"label": str, "p": float}, ...]
            }
        """
        if self.stage1 is None or self.stage2 is None:
            raise RuntimeError("Models not loaded")

        cfg = self.metadata.get("config", {})
        negative_label = cfg.get("negative_label", "not_escalated")
        other_label = cfg.get("other_label", "OTHER")
        esc_threshold = float(cfg.get("escalate_threshold", 0.5))
        team_threshold = float(cfg.get("team_threshold", 0.0))

        # Stage 1: Should escalate?
        p_escalate = float(self.stage1.predict_proba([text])[0, 1])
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

        # Stage 2: Which team?
        proba = self.stage2.predict_proba([text])[0]
        labels = self.stage2.named_steps["clf"].classes_.tolist()
        order = np.argsort(-proba)[: max(1, top_k)]

        # Build top-k list
        top = []
        for idx in order:
            top.append({"label": labels[idx], "p": float(proba[idx])})

        # Get best team prediction
        best_idx = int(order[0])
        best_label = labels[best_idx]
        best_p = float(proba[best_idx])

        # Apply team threshold
        if best_p < team_threshold:
            best_label = other_label

        result.update({
            "predicted_team": best_label,
            "p_team": best_p,
            "top_k": top,
        })

        return result

    def get_metrics(self) -> Dict:
        """Get training metrics from metadata."""
        if self.metadata is None:
            return {}
        return self.metadata.get("metrics", {})


def find_latest_model(base_dir: Path) -> Optional[Path]:
    """
    Find the most recent model run directory.

    Args:
        base_dir: Base directory containing run_* subdirectories

    Returns:
        Path to most recent run directory, or None if not found
    """
    if not base_dir.exists():
        return None

    runs = sorted(base_dir.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0] if runs else None
