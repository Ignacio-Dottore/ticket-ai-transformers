"""
Sparse Index Module (BM25)

Implements BM25 keyword-based retrieval for exact term matching.
Complements dense retrieval for hybrid search.
"""

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


logger = logging.getLogger(__name__)


@dataclass
class BM25Config:
    """Configuration for BM25 index."""
    k1: float = 1.5  # Term frequency saturation parameter
    b: float = 0.75  # Length normalization parameter
    tokenizer: Literal["simple", "whitespace"] = "simple"


def simple_tokenizer(text: str) -> list[str]:
    """
    Simple tokenizer: lowercase, split on whitespace, remove punctuation.

    Preserves technical terms like "goaigua.sensor_data" and code identifiers.
    """
    if not isinstance(text, str):
        return []

    # Lowercase
    text = text.lower()

    # Split on whitespace
    tokens = text.split()

    # Remove pure punctuation tokens but keep alphanumeric + dots/underscores
    # This preserves: "sensor_data", "goaigua.sensor", "api_v2", etc.
    cleaned = []
    for token in tokens:
        # Keep if contains letters/numbers
        if any(c.isalnum() for c in token):
            # Remove leading/trailing punctuation but keep internal dots/underscores
            token = token.strip('.,!?;:()[]{}"\'-')
            if token:
                cleaned.append(token)

    return cleaned


def whitespace_tokenizer(text: str) -> list[str]:
    """Simple whitespace tokenizer."""
    if not isinstance(text, str):
        return []
    return text.lower().split()


class SparseIndex:
    """
    BM25-based sparse retrieval index.

    Provides keyword matching for exact term retrieval,
    complementing semantic (dense) search.
    """

    def __init__(self, config: Optional[BM25Config] = None):
        self.config = config or BM25Config()
        self.bm25 = None
        self.metadata = None
        self.corpus_tokens = None
        self.source_type = None

        # Select tokenizer
        if self.config.tokenizer == "simple":
            self.tokenizer = simple_tokenizer
        else:
            self.tokenizer = whitespace_tokenizer

    def build(
        self,
        texts: list[str],
        metadata: pd.DataFrame,
        source_type: str,
    ) -> None:
        """
        Build BM25 index from text corpus.

        Args:
            texts: List of text documents
            metadata: DataFrame with document metadata
            source_type: Type of source ("docs", "tickets", "comments")
        """
        logger.info(f"Building BM25 index for {len(texts):,} {source_type}")

        if len(texts) != len(metadata):
            raise ValueError(
                f"Text count ({len(texts)}) doesn't match metadata count ({len(metadata)})"
            )

        # Tokenize corpus
        logger.info("Tokenizing corpus...")
        self.corpus_tokens = [self.tokenizer(text) for text in texts]

        # Build BM25 index
        logger.info("Building BM25 index...")
        self.bm25 = BM25Okapi(
            self.corpus_tokens,
            k1=self.config.k1,
            b=self.config.b,
        )

        self.metadata = metadata
        self.source_type = source_type

        logger.info(f"BM25 index built: {len(self.corpus_tokens):,} documents")

    def search(
        self,
        query: str,
        k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Search for documents matching the query.

        Args:
            query: Query string
            k: Number of top results to return

        Returns:
            scores: (k,) array of BM25 scores
            indices: (k,) array of document indices
            metadata: DataFrame with metadata for results
        """
        if self.bm25 is None:
            raise RuntimeError("Index not built. Call build() first.")

        # Tokenize query
        query_tokens = self.tokenizer(query)

        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_k_indices = np.argsort(scores)[::-1][:k]
        top_k_scores = scores[top_k_indices]

        # Build results metadata
        results = []
        for rank, (idx, score) in enumerate(zip(top_k_indices, top_k_scores)):
            meta = self.metadata.iloc[idx].to_dict()
            meta['rank'] = rank
            meta['bm25_score'] = float(score)
            results.append(meta)

        return top_k_scores, top_k_indices, pd.DataFrame(results)

    def batch_search(
        self,
        queries: list[str],
        k: int = 10,
    ) -> list[tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
        """
        Search multiple queries efficiently.

        Args:
            queries: List of query strings
            k: Number of results per query

        Returns:
            List of (scores, indices, metadata) tuples, one per query
        """
        results = []
        for query in queries:
            scores, indices, metadata = self.search(query, k=k)
            results.append((scores, indices, metadata))
        return results

    def save(self, index_path: Path, metadata_path: Path, config_path: Path) -> None:
        """Save BM25 index, metadata, and config to disk."""
        if self.bm25 is None:
            raise RuntimeError("No index to save")

        # Save BM25 index (using pickle)
        index_data = {
            'bm25': self.bm25,
            'corpus_tokens': self.corpus_tokens,
        }
        with open(index_path, 'wb') as f:
            pickle.dump(index_data, f)

        # Save metadata
        self.metadata.to_parquet(metadata_path, index=False)

        # Save config
        config_dict = {
            'k1': self.config.k1,
            'b': self.config.b,
            'tokenizer': self.config.tokenizer,
            'source_type': self.source_type,
            'num_documents': len(self.corpus_tokens),
        }

        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)

        logger.info(f"Saved BM25 index to {index_path}")
        logger.info(f"Saved metadata to {metadata_path}")
        logger.info(f"Saved config to {config_path}")

    @classmethod
    def load(
        cls,
        index_path: Path,
        metadata_path: Path,
        config_path: Path,
    ) -> "SparseIndex":
        """Load BM25 index, metadata, and config from disk."""
        # Load config
        with open(config_path) as f:
            config_dict = json.load(f)

        bm25_config = BM25Config(
            k1=config_dict.get('k1', 1.5),
            b=config_dict.get('b', 0.75),
            tokenizer=config_dict.get('tokenizer', 'simple'),
        )

        # Create instance
        sparse_index = cls(config=bm25_config)

        # Load index data
        with open(index_path, 'rb') as f:
            index_data = pickle.load(f)

        sparse_index.bm25 = index_data['bm25']
        sparse_index.corpus_tokens = index_data['corpus_tokens']

        # Load metadata
        sparse_index.metadata = pd.read_parquet(metadata_path)
        sparse_index.source_type = config_dict.get('source_type')

        logger.info(f"Loaded BM25 index with {len(sparse_index.corpus_tokens):,} documents")

        return sparse_index
