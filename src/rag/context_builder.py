"""
RAG Context Builder

Formats retrieval results into structured context for LLM prompts.
Handles different source types and context expansion strategies.
"""

import logging
from typing import Optional
from dataclasses import dataclass

import pandas as pd


logger = logging.getLogger(__name__)


@dataclass
class ContextConfig:
    """Configuration for context building."""
    max_chunks: int = 5  # Maximum chunks to include in context
    max_chars_per_chunk: int = 500  # Truncate long chunks
    include_metadata: bool = True  # Include source metadata in context
    include_scores: bool = False  # Include relevance scores
    separator: str = "\n\n---\n\n"  # Separator between chunks
    add_chunk_numbers: bool = True  # Number the chunks


class RAGContextBuilder:
    """
    Builds formatted context from retrieval results for LLM prompts.

    Takes hybrid search results and formats them into structured context
    that can be inserted into LLM prompts.
    """

    def __init__(self, config: Optional[ContextConfig] = None):
        self.config = config or ContextConfig()

    def build_context(
        self,
        results: pd.DataFrame,
        query: Optional[str] = None,
        max_chunks: Optional[int] = None,
    ) -> str:
        """
        Build formatted context from search results.

        Args:
            results: DataFrame from hybrid search with columns like:
                     source, hybrid_score, text content, metadata
            query: Optional query for reference
            max_chunks: Override default max_chunks

        Returns:
            Formatted context string ready for LLM prompt
        """
        max_chunks = max_chunks or self.config.max_chunks

        if len(results) == 0:
            return "No relevant information found."

        # Take top results
        top_results = results.head(max_chunks)

        context_parts = []

        for idx, row in top_results.iterrows():
            chunk_context = self._format_chunk(row, chunk_num=idx+1)
            context_parts.append(chunk_context)

        # Join with separator
        full_context = self.config.separator.join(context_parts)

        logger.info(f"Built context from {len(top_results)} chunks ({len(full_context)} chars)")
        return full_context

    def _format_chunk(self, row: pd.Series, chunk_num: int) -> str:
        """Format a single result chunk with metadata."""
        parts = []

        # Add chunk number
        if self.config.add_chunk_numbers:
            parts.append(f"[Source {chunk_num}]")

        # Add metadata
        if self.config.include_metadata:
            metadata_str = self._format_metadata(row)
            if metadata_str:
                parts.append(metadata_str)

        # Add text content
        text = self._extract_text(row)
        if text:
            # Truncate if needed
            if len(text) > self.config.max_chars_per_chunk:
                text = text[:self.config.max_chars_per_chunk] + "..."
            parts.append(text)

        # Add score if configured
        if self.config.include_scores and 'hybrid_score' in row:
            parts.append(f"(Relevance: {row['hybrid_score']:.3f})")

        return "\n".join(parts)

    def _format_metadata(self, row: pd.Series) -> str:
        """Format metadata for a chunk based on source type."""
        source = row.get('source', 'unknown')
        metadata_parts = []

        if source == 'docs':
            doc_id = row.get('doc_id', 'Unknown')
            page = row.get('page_index', 'N/A')
            metadata_parts.append(f"Document: {doc_id}, Page: {page}")

        elif source == 'tickets':
            ticket_id = self._first_present(row, ['ticket_id', 'id', 'key'], 'Unknown')
            metadata_parts.append(f"Ticket: {ticket_id}")

            # Add summary if available
            if 'summary' in row and pd.notna(row['summary']):
                summary = str(row['summary'])[:100]
                metadata_parts.append(f"Summary: {summary}")

        elif source == 'comments':
            ticket_id = self._first_present(row, ['ticket_id', 'id', 'key'], 'Unknown')
            comment_id = row.get('comment_id', 'Unknown')
            metadata_parts.append(f"Comment {comment_id} on Ticket {ticket_id}")

            # Add author if available
            if 'author_name' in row and pd.notna(row['author_name']):
                metadata_parts.append(f"By: {row['author_name']}")

        return " | ".join(metadata_parts) if metadata_parts else ""

    def _extract_text(self, row: pd.Series) -> str:
        """Extract text content from row based on source type."""
        source = row.get('source', 'unknown')

        # Check for expanded context first (from ContextRetriever)
        if 'full_context' in row and pd.notna(row['full_context']):
            return str(row['full_context'])

        # Source-specific text columns
        text_columns = {
            'docs': ['clean_text', 'text'],
            'tickets': ['full_narrative', 'narrative', 'description'],
            'comments': ['body_clean', 'body', 'text'],
        }

        columns_to_check = text_columns.get(source, ['text'])
        return self._first_present(row, columns_to_check, "")

    def _first_present(self, row: pd.Series, keys: list[str], default: str) -> str:
        """Return first non-null value from keys."""
        for key in keys:
            if key in row and pd.notna(row[key]):
                return str(row[key])
        return default

    def build_context_with_citations(
        self,
        results: pd.DataFrame,
        max_chunks: Optional[int] = None,
    ) -> tuple[str, list[dict]]:
        """
        Build context with separate citation list.

        Args:
            results: Search results DataFrame
            max_chunks: Max chunks to include

        Returns:
            (context_string, citations_list)
            citations_list contains dicts with source info for each chunk
        """
        max_chunks = max_chunks or self.config.max_chunks
        top_results = results.head(max_chunks)

        context_parts = []
        citations = []

        for idx, row in top_results.iterrows():
            # Build context chunk
            chunk_context = self._format_chunk(row, chunk_num=idx+1)
            context_parts.append(chunk_context)

            # Build citation
            citation = {
                'chunk_num': idx + 1,
                'source': row.get('source', 'unknown'),
                'score': float(row.get('hybrid_score', 0)),
            }

            # Add source-specific citation info
            source = row.get('source', 'unknown')
            if source == 'docs':
                citation['doc_id'] = row.get('doc_id')
                citation['page_index'] = row.get('page_index')
            elif source == 'tickets':
                citation['ticket_id'] = self._first_present(row, ['ticket_id', 'id', 'key'], None)
            elif source == 'comments':
                citation['comment_id'] = row.get('comment_id')
                citation['ticket_id'] = self._first_present(row, ['ticket_id', 'id', 'key'], None)

            citations.append(citation)

        context = self.config.separator.join(context_parts)
        return context, citations
