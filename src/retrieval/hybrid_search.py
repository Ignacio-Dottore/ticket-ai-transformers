"""
Hybrid Search Engine

Combines dense (embedding-based) and sparse (BM25) retrieval
with configurable fusion strategies for optimal results.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from .vector_index import VectorIndex
from .sparse_index import SparseIndex
from .reranker import Reranker, RerankerConfig, get_text_column_for_source
from .context_retrieval import ContextRetriever
from .cache import QueryCache, CacheConfig


logger = logging.getLogger(__name__)


class FusionMethod(str, Enum):
    """Methods for combining dense and sparse retrieval scores."""
    RRF = "rrf"  # Reciprocal Rank Fusion
    WEIGHTED = "weighted"  # Weighted score combination
    LINEAR = "linear"  # Linear combination of normalized scores


def _default_model_path() -> str:
    """Use local model if available, otherwise download from HF Hub."""
    local_path = Path("models/bge-m3")
    return str(local_path) if local_path.exists() else "BAAI/bge-m3"


@dataclass
class HybridConfig:
    """Configuration for hybrid search."""
    # Model settings (HF Hub name or local path)
    model_path: str = field(default_factory=_default_model_path)
    max_seq_len: int = 512
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Search settings
    top_k: int = 10
    min_score: float = 0.0

    # Sources to search
    sources: list[str] = field(default_factory=lambda: ["docs", "tickets", "comments"])

    # Fusion settings
    fusion_method: FusionMethod = FusionMethod.RRF
    dense_weight: float = 0.7  # For weighted/linear fusion
    sparse_weight: float = 0.3  # For weighted/linear fusion
    rrf_k: int = 60  # RRF parameter (higher = less emphasis on rank)

    # Retrieval strategy per search
    dense_top_k: int = 20  # Get more candidates from each method
    sparse_top_k: int = 20  # Then fuse and re-rank

    # Phase 1 Optimizations
    enable_reranking: bool = True  # Cross-encoder re-ranking
    enable_context: bool = True  # Contextual chunk retrieval for docs
    enable_cache: bool = True  # Query result caching

    # Re-ranking settings
    rerank_top_k: int = 50  # Retrieve more candidates for re-ranking
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Context settings
    context_window: int = 1  # ±1 chunk for docs

    # Cache settings
    cache_size: int = 1000  # Max cached queries
    cache_ttl: Optional[int] = 3600  # 1 hour TTL


class HybridSearchEngine:
    """
    Hybrid search engine combining dense and sparse retrieval.

    Features:
    - Dense retrieval (semantic similarity via embeddings)
    - Sparse retrieval (keyword matching via BM25)
    - Multiple fusion strategies (RRF, weighted, linear)
    - Per-source index management
    """

    def __init__(self, config: HybridConfig):
        self.config = config
        self.model = None
        self.dense_indexes: dict[str, VectorIndex] = {}
        self.sparse_indexes: dict[str, SparseIndex] = {}

        # Phase 1 optimization components
        self.reranker: Optional[Reranker] = None
        self.context_retriever: Optional[ContextRetriever] = None
        self.cache: Optional[QueryCache] = None
        self.all_chunks_cache: dict[str, pd.DataFrame] = {}  # Cache full metadata for context

        # Initialize optimizations if enabled
        if config.enable_reranking:
            reranker_config = RerankerConfig(
                model_name=config.rerank_model,
                device=config.device,
            )
            self.reranker = Reranker(reranker_config)

        if config.enable_context:
            self.context_retriever = ContextRetriever(
                context_window=config.context_window,
            )

        if config.enable_cache:
            cache_config = CacheConfig(
                max_size=config.cache_size,
                ttl_seconds=config.cache_ttl,
            )
            self.cache = QueryCache(cache_config)

    def load_model(self) -> None:
        """Load the sentence transformer model for query encoding."""
        logger.info(f"Loading model {self.config.model_path} on {self.config.device}")
        self.model = SentenceTransformer(
            self.config.model_path,
            device=self.config.device,
        )
        self.model.max_seq_length = self.config.max_seq_len
        logger.info(f"Model loaded: {self.model.get_sentence_embedding_dimension()}-dim embeddings")

        # Load reranker model if enabled
        if self.reranker is not None:
            self.reranker.load_model()

    def load_indexes(
        self,
        source_type: Literal["docs", "tickets", "comments"],
        dense_index_path: Path,
        dense_metadata_path: Path,
        dense_config_path: Path,
        sparse_index_path: Path,
        sparse_metadata_path: Path,
        sparse_config_path: Path,
        skip_on_memory_error: bool = True,
        use_mmap: bool = False,
        minimal_metadata: bool = False,
    ) -> None:
        """
        Load both dense and sparse indexes for a source.

        Args:
            source_type: Type of source (docs, tickets, comments)
            dense_index_path: Path to dense FAISS index
            dense_metadata_path: Path to dense metadata
            dense_config_path: Path to dense config
            sparse_index_path: Path to sparse BM25 index
            sparse_metadata_path: Path to sparse metadata
            sparse_config_path: Path to sparse config
            skip_on_memory_error: If True, log warning and skip instead of crashing
            use_mmap: If True, use memory-mapped loading (slower but 70% less RAM)
            minimal_metadata: If True, only load essential metadata columns
        """
        logger.info(f"Loading indexes for {source_type}")

        # Warn about large indexes
        if source_type == "comments":
            import json
            try:
                with open(dense_config_path) as f:
                    cfg = json.load(f)
                    num_vectors = cfg.get("num_vectors", 0)
                    est_gb = num_vectors * 1024 * 4 / (1024**3)  # 1024-dim float32

                    if num_vectors > 100000:
                        logger.warning("=" * 70)
                        logger.warning(f"⚠️  LARGE INDEX WARNING: {source_type}")
                        logger.warning(f"  Vectors: {num_vectors:,}")
                        logger.warning(f"  Estimated RAM: ~{est_gb:.1f}GB")
                        logger.warning("  This may cause out-of-memory errors!")
                        logger.warning("=" * 70)
            except Exception:
                pass

        try:
            # Determine metadata columns to load (if minimal_metadata requested)
            metadata_cols = None
            if minimal_metadata and source_type == "comments":
                # Only load essential columns for comments to save RAM
                metadata_cols = ['comment_id', 'ticket_id', 'body_clean', 'source']
                logger.info(f"Using minimal metadata mode for {source_type} (saves ~60% RAM)")

            # Load dense index
            self.dense_indexes[source_type] = VectorIndex.load(
                index_path=dense_index_path,
                metadata_path=dense_metadata_path,
                config_path=dense_config_path,
                use_mmap=use_mmap,
                metadata_columns=metadata_cols,
            )

            # Load sparse index
            self.sparse_indexes[source_type] = SparseIndex.load(
                index_path=sparse_index_path,
                metadata_path=sparse_metadata_path,
                config_path=sparse_config_path,
            )

            # Load full metadata for context retrieval
            if self.config.enable_context and source_type == "docs":
                logger.info(f"Loading full metadata for {source_type} context retrieval")
                self.all_chunks_cache[source_type] = pd.read_parquet(dense_metadata_path)

            logger.info(f"✓ Loaded {source_type} indexes (dense + sparse)")

        except MemoryError as e:
            if skip_on_memory_error:
                logger.error(f"❌ Out of memory loading {source_type} indexes!")
                logger.error(f"   Skipping {source_type} - it will not be available for search")
                logger.error(f"   To fix: Use a lighter index or add more RAM")
                logger.error(f"   Error: {e}")
                # Don't add to indexes, skip this source
            else:
                raise
        except Exception as e:
            logger.error(f"Failed to load {source_type} indexes: {e}")
            if not skip_on_memory_error:
                raise

    def encode_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Encode query for dense retrieval."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        embedding = self.model.encode(
            [query],
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding[0]

    def _reciprocal_rank_fusion(
        self,
        dense_results: pd.DataFrame,
        sparse_results: pd.DataFrame,
        k: int = 60,
    ) -> pd.DataFrame:
        """
        Reciprocal Rank Fusion (RRF) score combination.

        RRF(d) = sum_r [ 1 / (k + rank_r(d)) ]
        where r iterates over all retrieval methods.

        This is rank-based and doesn't require score normalization.
        """
        # Create a dict to accumulate RRF scores
        rrf_scores = {}
        doc_data = {}

        # Process dense results
        for _, row in dense_results.iterrows():
            doc_id = self._get_doc_id(row)
            rank = row['rank']
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
            if doc_id not in doc_data:
                doc_data[doc_id] = row.to_dict()
                doc_data[doc_id]['dense_rank'] = rank
                doc_data[doc_id]['dense_score'] = row.get('score', 0)

        # Process sparse results
        for _, row in sparse_results.iterrows():
            doc_id = self._get_doc_id(row)
            rank = row['rank']
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
            if doc_id not in doc_data:
                doc_data[doc_id] = row.to_dict()
            doc_data[doc_id]['sparse_rank'] = rank
            doc_data[doc_id]['sparse_score'] = row.get('bm25_score', 0)

        # Build combined results
        combined = []
        for doc_id, score in rrf_scores.items():
            data = doc_data[doc_id].copy()
            data['hybrid_score'] = score
            data['fusion_method'] = 'rrf'
            combined.append(data)

        # Sort by RRF score
        df = pd.DataFrame(combined)
        df = df.sort_values('hybrid_score', ascending=False)
        df['rank'] = range(len(df))

        return df

    def _weighted_fusion(
        self,
        dense_results: pd.DataFrame,
        sparse_results: pd.DataFrame,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> pd.DataFrame:
        """
        Weighted score fusion.

        Directly combines normalized scores with weights.
        """
        doc_scores = {}
        doc_data = {}

        # Normalize dense scores to [0, 1]
        if len(dense_results) > 0:
            dense_max = dense_results['score'].max() if dense_results['score'].max() > 0 else 1.0
            for _, row in dense_results.iterrows():
                doc_id = self._get_doc_id(row)
                norm_score = row['score'] / dense_max
                doc_scores[doc_id] = doc_scores.get(doc_id, 0) + dense_weight * norm_score
                if doc_id not in doc_data:
                    doc_data[doc_id] = row.to_dict()
                    doc_data[doc_id]['dense_score'] = row['score']
                    doc_data[doc_id]['dense_rank'] = row['rank']

        # Normalize sparse scores to [0, 1]
        if len(sparse_results) > 0:
            sparse_max = sparse_results['bm25_score'].max() if sparse_results['bm25_score'].max() > 0 else 1.0
            for _, row in sparse_results.iterrows():
                doc_id = self._get_doc_id(row)
                norm_score = row['bm25_score'] / sparse_max
                doc_scores[doc_id] = doc_scores.get(doc_id, 0) + sparse_weight * norm_score
                if doc_id not in doc_data:
                    doc_data[doc_id] = row.to_dict()
                doc_data[doc_id]['sparse_score'] = row['bm25_score']
                doc_data[doc_id]['sparse_rank'] = row['rank']

        # Build combined results
        combined = []
        for doc_id, score in doc_scores.items():
            data = doc_data[doc_id].copy()
            data['hybrid_score'] = score
            data['fusion_method'] = 'weighted'
            combined.append(data)

        # Sort by hybrid score
        df = pd.DataFrame(combined)
        df = df.sort_values('hybrid_score', ascending=False)
        df['rank'] = range(len(df))

        return df

    def _get_doc_id(self, row: pd.Series) -> str:
        """Get unique document identifier from row."""
        def first_present(keys: list[str], default: str) -> str:
            for key in keys:
                if key in row and pd.notna(row[key]):
                    return row[key]
            return default

        source = row.get('source', '')
        if source == 'docs':
            doc_id = first_present(['doc_id', 'id'], 'unknown_doc')
            page = first_present(['page_index', 'page'], '0')
            chunk = first_present(['chunk_index', 'chunk'], '0')
            return f"doc_{doc_id}_{page}_{chunk}"
        elif source == 'tickets':
            ticket_id = first_present(['ticket_id', 'id', 'key'], 'unknown_ticket')
            return f"ticket_{ticket_id}"
        elif source == 'comments':
            comment_id = first_present(['comment_id', 'id'], 'unknown_comment')
            return f"comment_{comment_id}"
        else:
            # Fallback
            return str(hash(str(row.to_dict())))

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        sources: Optional[list[str]] = None,
        fusion_method: Optional[FusionMethod] = None,
    ) -> pd.DataFrame:
        """
        Hybrid search across specified sources with Phase 1 optimizations.

        Optimizations applied:
        1. Cache check - Return cached results if available (~0ms)
        2. Hybrid retrieval - Dense + sparse fusion
        3. Re-ranking - Cross-encoder re-ranking of top candidates
        4. Context - Add surrounding chunks for doc results

        Args:
            query: Search query
            top_k: Number of final results (overrides config)
            min_score: Minimum hybrid score threshold (overrides config)
            sources: Sources to search (overrides config)
            fusion_method: Fusion method (overrides config)

        Returns:
            DataFrame with ranked results
        """
        top_k = top_k or self.config.top_k
        min_score = min_score or self.config.min_score
        sources = sources or self.config.sources
        fusion_method = fusion_method or self.config.fusion_method

        # OPTIMIZATION 1: Check cache
        if self.cache is not None:
            cached = self.cache.get(
                query=query,
                top_k=top_k,
                sources=sources,
                fusion_method=str(fusion_method),
                min_score=min_score,
            )
            if cached is not None:
                logger.info("Cache hit! Returning cached results")
                return cached

        # Encode query for dense retrieval
        query_vector = self.encode_query(query)

        all_results = []

        for source in sources:
            if source not in self.dense_indexes or source not in self.sparse_indexes:
                logger.warning(f"Indexes for {source} not fully loaded, skipping")
                continue

            # Dense retrieval
            _, _, dense_results = self.dense_indexes[source].search(
                query_vectors=query_vector.reshape(1, -1),
                k=self.config.dense_top_k,
            )
            dense_results['source'] = source

            # Sparse retrieval
            _, _, sparse_results = self.sparse_indexes[source].search(
                query=query,
                k=self.config.sparse_top_k,
            )
            sparse_results['source'] = source

            # Fuse results
            if fusion_method == FusionMethod.RRF:
                fused = self._reciprocal_rank_fusion(
                    dense_results, sparse_results, k=self.config.rrf_k
                )
            elif fusion_method in [FusionMethod.WEIGHTED, FusionMethod.LINEAR]:
                fused = self._weighted_fusion(
                    dense_results,
                    sparse_results,
                    dense_weight=self.config.dense_weight,
                    sparse_weight=self.config.sparse_weight,
                )
            else:
                raise ValueError(f"Unknown fusion method: {fusion_method}")

            all_results.append(fused)

        if not all_results:
            logger.warning("No results found")
            return pd.DataFrame()

        # Combine results from all sources
        combined = pd.concat(all_results, ignore_index=True)
        combined = combined.sort_values('hybrid_score', ascending=False)

        # Filter by minimum score
        if min_score > 0:
            combined = combined[combined['hybrid_score'] >= min_score]

        # OPTIMIZATION 2: Re-ranking with cross-encoder
        if self.reranker is not None and len(combined) > 0:
            # Get more candidates for re-ranking
            rerank_candidates = combined.head(self.config.rerank_top_k)

            # Determine text column based on sources
            if len(rerank_candidates) > 0:
                # Get text column for first result's source
                first_source = rerank_candidates.iloc[0]['source']
                text_col = get_text_column_for_source(
                    first_source,
                    available_columns=rerank_candidates.columns,
                )

                # Re-rank
                combined = self.reranker.rerank(
                    query=query,
                    results=rerank_candidates,
                    text_column=text_col,
                    top_k=None,  # Re-rank all candidates
                )

        # OPTIMIZATION 3: Add context for doc results
        if self.context_retriever is not None:
            for source in sources:
                if source == "docs" and source in self.all_chunks_cache:
                    # Filter to doc results
                    doc_mask = combined['source'] == 'docs'
                    if doc_mask.any():
                        doc_results = combined[doc_mask]
                        doc_results_with_context = self.context_retriever.add_context_to_results(
                            results=doc_results,
                            all_chunks=self.all_chunks_cache[source],
                            source_type=source,
                        )
                        # Update combined with context
                        combined.loc[doc_mask, doc_results_with_context.columns] = doc_results_with_context

        # Return top-k
        result = combined.head(top_k).reset_index(drop=True)
        result['rank'] = range(len(result))

        # Cache results
        if self.cache is not None:
            self.cache.put(
                query=query,
                top_k=top_k,
                sources=sources,
                fusion_method=str(fusion_method),
                results=result,
                min_score=min_score,
            )

        return result

    def get_context_for_ticket(
        self,
        ticket_text: str,
        top_k_docs: int = 5,
        top_k_comments: int = 3,
    ) -> dict[str, pd.DataFrame]:
        """
        Retrieve relevant context for a ticket using hybrid search.

        Args:
            ticket_text: Ticket description/summary
            top_k_docs: Number of documentation chunks
            top_k_comments: Number of similar comments

        Returns:
            Dictionary with "docs" and "comments" DataFrames
        """
        results = {}

        if "docs" in self.dense_indexes and "docs" in self.sparse_indexes:
            results["docs"] = self.search(
                query=ticket_text,
                top_k=top_k_docs,
                sources=["docs"],
            )

        if "comments" in self.dense_indexes and "comments" in self.sparse_indexes:
            results["comments"] = self.search(
                query=ticket_text,
                top_k=top_k_comments,
                sources=["comments"],
            )

        return results

    def get_cache_stats(self) -> Optional[dict]:
        """Get cache statistics."""
        if self.cache is not None:
            return self.cache.get_stats()
        return None

    def clear_cache(self) -> None:
        """Clear the query cache."""
        if self.cache is not None:
            self.cache.clear()
            logger.info("Cache cleared")
