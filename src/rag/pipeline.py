"""
RAG Pipeline

Main pipeline orchestrating retrieval → context building → LLM generation.
Integrates hybrid search, context construction, and LLM inference.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Iterator

import pandas as pd

from src.retrieval.hybrid_search import HybridSearchEngine, HybridConfig, FusionMethod
from .context_builder import RAGContextBuilder, ContextConfig
from .llm_client import create_llm_client, LLMConfig, LLMProvider
from .prompts import (
    get_prompt_template,
    auto_select_prompt_type,
    PromptType,
    PromptTemplate,
)


logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """Configuration for RAG pipeline."""
    # Hybrid search config
    hybrid_config: HybridConfig = field(default_factory=HybridConfig)

    # Context builder config
    context_config: ContextConfig = field(default_factory=ContextConfig)

    # LLM config
    llm_config: LLMConfig = field(default_factory=LLMConfig)

    # Prompt settings
    default_prompt_type: PromptType = PromptType.TECHNICAL_SUPPORT
    auto_select_prompt: bool = True  # Auto-select prompt based on query

    # RAG settings
    include_citations: bool = True  # Include source citations in response
    min_context_chunks: int = 1  # Minimum chunks needed to generate answer


@dataclass
class RAGResponse:
    """Response from RAG pipeline."""
    query: str
    answer: str
    context: str
    citations: Optional[list[dict]] = None
    retrieval_results: Optional[pd.DataFrame] = None
    prompt_used: Optional[str] = None
    prompt_type: Optional[PromptType] = None
    num_chunks_used: int = 0


class RAGPipeline:
    """
    Complete RAG pipeline for question answering.

    Flow:
    1. Query → Hybrid Search (retrieve relevant chunks)
    2. Retrieved chunks → Context Builder (format for LLM)
    3. Query + Context → LLM (generate answer)
    4. Return answer with citations
    """

    def __init__(self, config: RAGConfig):
        self.config = config

        # Initialize components
        self.search_engine = HybridSearchEngine(config.hybrid_config)
        self.context_builder = RAGContextBuilder(config.context_config)
        self.llm_client = create_llm_client(config.llm_config)

        logger.info("RAG Pipeline initialized")

    def load_indexes(
        self,
        index_dir: Path = Path("results/indexes"),
        sources: Optional[list[str]] = None,
        low_memory_mode: bool = False,
    ) -> None:
        """
        Load hybrid search indexes.

        Args:
            index_dir: Directory containing index files
            sources: List of sources to load (default: all)
            low_memory_mode: If True, use memory-efficient loading for large indexes
                           (mmap + minimal metadata for comments)
        """
        # Ensure index_dir is a Path
        index_dir = Path(index_dir) if isinstance(index_dir, str) else index_dir
        sources = sources or self.config.hybrid_config.sources

        logger.info("Loading embedding model...")
        self.search_engine.load_model()

        if low_memory_mode:
            logger.info("🔧 Low memory mode enabled - using efficient loading for large indexes")

        logger.info(f"Loading indexes for sources: {sources}")
        for source in sources:
            try:
                # Use memory-efficient loading for comments in low_memory_mode
                use_mmap = low_memory_mode and source == "comments"
                minimal_meta = low_memory_mode and source == "comments"

                self.search_engine.load_indexes(
                    source_type=source,
                    dense_index_path=index_dir / f"{source}_dense.index",
                    dense_metadata_path=index_dir / f"{source}_dense_metadata.parquet",
                    dense_config_path=index_dir / f"{source}_dense_config.json",
                    sparse_index_path=index_dir / f"{source}_sparse.pkl",
                    sparse_metadata_path=index_dir / f"{source}_sparse_metadata.parquet",
                    sparse_config_path=index_dir / f"{source}_sparse_config.json",
                    use_mmap=use_mmap,
                    minimal_metadata=minimal_meta,
                )
            except Exception as e:
                logger.warning(f"Failed to load indexes for {source}: {e}")

        logger.info(f"Loaded {len(self.search_engine.dense_indexes)} sources")

    def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        sources: Optional[list[str]] = None,
        prompt_type: Optional[PromptType] = None,
        fusion_method: Optional[FusionMethod] = None,
    ) -> RAGResponse:
        """
        Execute RAG pipeline for a query.

        Args:
            query: User's question
            top_k: Number of chunks to retrieve (default from config)
            sources: Sources to search (default: all)
            prompt_type: Override prompt type selection
            fusion_method: Override fusion method

        Returns:
            RAGResponse with answer and metadata
        """
        logger.info(f"Processing query: {query}")

        # Step 1: Retrieve relevant chunks
        retrieval_results = self._retrieve(query, top_k, sources, fusion_method)

        if len(retrieval_results) < self.config.min_context_chunks:
            logger.warning(f"Insufficient context: only {len(retrieval_results)} chunks found")
            return RAGResponse(
                query=query,
                answer="I don't have enough relevant information to answer this question confidently.",
                context="",
                num_chunks_used=0,
                retrieval_results=retrieval_results,
            )

        # Step 2: Build context from results
        if self.config.include_citations:
            context, citations = self.context_builder.build_context_with_citations(
                retrieval_results,
                max_chunks=self.config.context_config.max_chunks,
            )
        else:
            context = self.context_builder.build_context(
                retrieval_results,
                query=query,
                max_chunks=self.config.context_config.max_chunks,
            )
            citations = None

        # Step 3: Select prompt template
        if prompt_type is None and self.config.auto_select_prompt:
            prompt_type = auto_select_prompt_type(query)
        elif prompt_type is None:
            prompt_type = self.config.default_prompt_type

        template = get_prompt_template(prompt_type)

        # Step 4: Format prompt
        prompt = template.format(query=query, context=context)

        logger.info(f"Using prompt type: {prompt_type}")
        logger.info(f"Prompt length: {len(prompt)} chars")

        # Step 5: Generate answer
        answer = self.llm_client.generate(prompt)

        logger.info(f"Generated answer: {len(answer)} chars")

        # Step 6: Return response
        return RAGResponse(
            query=query,
            answer=answer,
            context=context,
            citations=citations,
            retrieval_results=retrieval_results,
            prompt_used=prompt,
            prompt_type=prompt_type,
            num_chunks_used=len(retrieval_results.head(self.config.context_config.max_chunks)),
        )

    def query_stream(
        self,
        query: str,
        top_k: Optional[int] = None,
        sources: Optional[list[str]] = None,
        prompt_type: Optional[PromptType] = None,
        fusion_method: Optional[FusionMethod] = None,
    ) -> Iterator[str]:
        """
        Execute RAG pipeline with streaming response.

        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            sources: Sources to search
            prompt_type: Override prompt type
            fusion_method: Override fusion method

        Yields:
            Chunks of generated answer
        """
        logger.info(f"Processing streaming query: {query}")

        # Retrieve and build context (same as non-streaming)
        retrieval_results = self._retrieve(query, top_k, sources, fusion_method)

        if len(retrieval_results) < self.config.min_context_chunks:
            yield "I don't have enough relevant information to answer this question confidently."
            return

        context = self.context_builder.build_context(
            retrieval_results,
            query=query,
            max_chunks=self.config.context_config.max_chunks,
        )

        if prompt_type is None and self.config.auto_select_prompt:
            prompt_type = auto_select_prompt_type(query)
        elif prompt_type is None:
            prompt_type = self.config.default_prompt_type

        template = get_prompt_template(prompt_type)
        prompt = template.format(query=query, context=context)

        # Stream answer
        for chunk in self.llm_client.generate_stream(prompt):
            yield chunk

    def _retrieve(
        self,
        query: str,
        top_k: Optional[int],
        sources: Optional[list[str]],
        fusion_method: Optional[FusionMethod],
    ) -> pd.DataFrame:
        """Execute retrieval step."""
        top_k = top_k or self.config.hybrid_config.top_k
        sources = sources or self.config.hybrid_config.sources
        fusion_method = fusion_method or self.config.hybrid_config.fusion_method

        results = self.search_engine.search(
            query=query,
            top_k=top_k,
            sources=sources,
            fusion_method=fusion_method,
        )

        logger.info(f"Retrieved {len(results)} results from {sources}")
        return results

    def get_retrieval_only(
        self,
        query: str,
        top_k: Optional[int] = None,
        sources: Optional[list[str]] = None,
        fusion_method: Optional[FusionMethod] = None,
    ) -> pd.DataFrame:
        """
        Get retrieval results without LLM generation.

        Useful for debugging or when you just need search results.

        Args:
            query: Search query
            top_k: Number of results
            sources: Sources to search
            fusion_method: Fusion method

        Returns:
            DataFrame of search results
        """
        return self._retrieve(query, top_k, sources, fusion_method)

    def evaluate_answer_faithfulness(self, response: RAGResponse) -> str:
        """
        Evaluate if an answer is faithful to the context.

        Uses LLM to check faithfulness (useful for quality control).

        Args:
            response: RAG response to evaluate

        Returns:
            Evaluation result
        """
        from .prompts import create_faithfulness_check_prompt

        eval_prompt = create_faithfulness_check_prompt(
            query=response.query,
            context=response.context,
            answer=response.answer,
        )

        evaluation = self.llm_client.generate(eval_prompt)
        return evaluation
