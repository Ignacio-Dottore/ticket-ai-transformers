"""
Re-ranking Module

Implements cross-encoder re-ranking for improved retrieval accuracy.
Cross-encoders jointly encode query+document pairs for better relevance scoring.
"""

import logging
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder


logger = logging.getLogger(__name__)


@dataclass
class RerankerConfig:
    """Configuration for cross-encoder re-ranker."""
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 32
    max_length: int = 512


class Reranker:
    """
    Cross-encoder based re-ranker.

    Re-ranks initial retrieval results using a cross-encoder model
    that jointly encodes query and document for better relevance scoring.

    Typical workflow:
    1. Retrieve top-50 candidates with bi-encoder (fast)
    2. Re-rank to top-10 with cross-encoder (accurate)
    """

    def __init__(self, config: Optional[RerankerConfig] = None):
        self.config = config or RerankerConfig()
        self.model = None

    def load_model(self) -> None:
        """Load cross-encoder model."""
        logger.info(f"Loading cross-encoder: {self.config.model_name}")
        self.model = CrossEncoder(
            self.config.model_name,
            max_length=self.config.max_length,
            device=self.config.device,
        )
        logger.info(f"Cross-encoder loaded on {self.config.device}")

    def rerank(
        self,
        query: str,
        results: pd.DataFrame,
        text_column: str = "text",
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Re-rank results using cross-encoder scores.

        Args:
            query: Query string
            results: DataFrame with initial results
            text_column: Column name containing text to score
            top_k: Number of top results to return (None = all)

        Returns:
            Re-ranked DataFrame with 'rerank_score' column
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if len(results) == 0:
            return results

        # Prepare query-document pairs
        pairs = []
        valid_indices = []

        for idx, row in results.iterrows():
            # Get text from appropriate column
            if text_column in row and pd.notna(row[text_column]):
                text = str(row[text_column])
                pairs.append([query, text])
                valid_indices.append(idx)

        if not pairs:
            logger.warning("No valid texts found for re-ranking")
            return results

        # Score with cross-encoder
        logger.info(f"Re-ranking {len(pairs)} results with cross-encoder...")
        scores = self.model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )

        # Add scores to results
        results = results.copy()
        results['rerank_score'] = np.nan

        for idx, score in zip(valid_indices, scores):
            results.loc[idx, 'rerank_score'] = float(score)

        # Sort by rerank score
        results = results.sort_values('rerank_score', ascending=False, na_position='last')

        # Keep top-k
        if top_k is not None:
            results = results.head(top_k)

        # Reset index and add new rank
        results = results.reset_index(drop=True)
        results['rerank_rank'] = range(len(results))

        logger.info(f"Re-ranking complete. Top score: {results['rerank_score'].max():.4f}")

        return results

    def batch_rerank(
        self,
        queries: list[str],
        results_list: list[pd.DataFrame],
        text_column: str = "text",
        top_k: Optional[int] = None,
    ) -> list[pd.DataFrame]:
        """
        Re-rank results for multiple queries.

        Args:
            queries: List of query strings
            results_list: List of DataFrames (one per query)
            text_column: Column containing text
            top_k: Number of top results per query

        Returns:
            List of re-ranked DataFrames
        """
        reranked = []
        for query, results in zip(queries, results_list):
            reranked_results = self.rerank(
                query=query,
                results=results,
                text_column=text_column,
                top_k=top_k,
            )
            reranked.append(reranked_results)
        return reranked


def get_text_column_for_source(
    source: str,
    available_columns: Optional[Iterable[str]] = None,
) -> str:
    """
    Get the appropriate text column name for a source type.

    If available_columns is provided, return the first matching column from the
    candidates. Otherwise return the default candidate for the source.
    """
    candidate_mapping = {
        'docs': ['clean_text'],
        'tickets': ['full_narrative', 'narrative'],
        'comments': ['body_clean'],
    }
    candidates = candidate_mapping.get(source, ['text'])

    if available_columns is not None:
        available = set(available_columns)
        for col in candidates:
            if col in available:
                return col

        for fallback in ['text', 'content']:
            if fallback in available:
                return fallback

    return candidates[0]
