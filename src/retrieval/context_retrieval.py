"""
Contextual Retrieval Module

Retrieves surrounding chunks to provide better context for documentation results.
When a doc chunk is retrieved, also fetches adjacent chunks from the same document.
"""

import logging
from typing import Optional

import pandas as pd


logger = logging.getLogger(__name__)


class ContextRetriever:
    """
    Retrieves surrounding chunks for better context.

    For documentation chunks, retrieves N chunks before and after
    to provide fuller context for understanding.
    """

    def __init__(
        self,
        context_window: int = 1,
        merge_strategy: str = "concat",
    ):
        """
        Args:
            context_window: Number of chunks to retrieve before/after (1 = ±1 chunk)
            merge_strategy: How to combine chunks ("concat" or "separate")
        """
        self.context_window = context_window
        self.merge_strategy = merge_strategy

    def add_context_to_results(
        self,
        results: pd.DataFrame,
        all_chunks: pd.DataFrame,
        source_type: str = "docs",
    ) -> pd.DataFrame:
        """
        Add surrounding chunks as context to doc results.

        Args:
            results: Search results DataFrame
            all_chunks: Full DataFrame with all chunks (from metadata file)
            source_type: Type of source ("docs", "tickets", "comments")

        Returns:
            Results with added context columns
        """
        # Only apply to docs (tickets/comments don't have chunk sequences)
        if source_type != "docs":
            return results

        if len(results) == 0:
            return results

        logger.info(f"Adding context (±{self.context_window} chunks) to {len(results)} results")

        results = results.copy()
        results['context_before'] = None
        results['context_after'] = None
        results['full_context'] = None

        for idx, row in results.iterrows():
            doc_id = row['doc_id']
            page_index = row['page_index']
            chunk_index = row['chunk_index']

            # Get all chunks from same doc/page
            same_page = all_chunks[
                (all_chunks['doc_id'] == doc_id) &
                (all_chunks['page_index'] == page_index)
            ].sort_values('chunk_index')

            # Get context chunks
            before_chunks = same_page[
                (same_page['chunk_index'] >= chunk_index - self.context_window) &
                (same_page['chunk_index'] < chunk_index)
            ]['clean_text'].tolist()

            after_chunks = same_page[
                (same_page['chunk_index'] > chunk_index) &
                (same_page['chunk_index'] <= chunk_index + self.context_window)
            ]['clean_text'].tolist()

            current_chunk = row.get('clean_text', '')

            # Store context
            results.at[idx, 'context_before'] = ' '.join(before_chunks) if before_chunks else ''
            results.at[idx, 'context_after'] = ' '.join(after_chunks) if after_chunks else ''

            # Combine for full context
            if self.merge_strategy == "concat":
                full_context = ' '.join([
                    ' '.join(before_chunks),
                    current_chunk,
                    ' '.join(after_chunks),
                ]).strip()
                results.at[idx, 'full_context'] = full_context

        logger.info("Context added successfully")
        return results

    def get_expanded_context(
        self,
        doc_id: str,
        page_index: int,
        chunk_index: int,
        all_chunks: pd.DataFrame,
        window: Optional[int] = None,
    ) -> dict:
        """
        Get expanded context for a specific chunk.

        Args:
            doc_id: Document ID
            page_index: Page index
            chunk_index: Chunk index
            all_chunks: Full chunks DataFrame
            window: Context window (overrides default)

        Returns:
            Dictionary with before/current/after/full text
        """
        window = window or self.context_window

        # Get all chunks from same page
        same_page = all_chunks[
            (all_chunks['doc_id'] == doc_id) &
            (all_chunks['page_index'] == page_index)
        ].sort_values('chunk_index')

        # Get chunks
        before = same_page[
            (same_page['chunk_index'] >= chunk_index - window) &
            (same_page['chunk_index'] < chunk_index)
        ]['clean_text'].tolist()

        current = same_page[
            same_page['chunk_index'] == chunk_index
        ]['clean_text'].tolist()

        after = same_page[
            (same_page['chunk_index'] > chunk_index) &
            (same_page['chunk_index'] <= chunk_index + window)
        ]['clean_text'].tolist()

        current_text = current[0] if current else ''

        return {
            'before': ' '.join(before),
            'current': current_text,
            'after': ' '.join(after),
            'full': ' '.join(before + [current_text] + after).strip(),
        }

    def get_full_document_context(
        self,
        doc_id: str,
        page_index: int,
        all_chunks: pd.DataFrame,
    ) -> str:
        """
        Get all chunks from a document page.

        Useful when you need the complete page content.

        Args:
            doc_id: Document ID
            page_index: Page index
            all_chunks: Full chunks DataFrame

        Returns:
            Combined text from all chunks on the page
        """
        page_chunks = all_chunks[
            (all_chunks['doc_id'] == doc_id) &
            (all_chunks['page_index'] == page_index)
        ].sort_values('chunk_index')

        return ' '.join(page_chunks['clean_text'].tolist())
