"""
Query Result Caching Module

Implements LRU cache for query results to speed up repeated searches.
"""

import hashlib
import logging
import pickle
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any

import pandas as pd


logger = logging.getLogger(__name__)


@dataclass
class CacheConfig:
    """Configuration for query result cache."""
    max_size: int = 1000  # Maximum number of cached queries
    ttl_seconds: Optional[int] = None  # Time-to-live (None = no expiration)
    persist_path: Optional[Path] = None  # Path to save cache on disk


class QueryCache:
    """
    LRU (Least Recently Used) cache for query results.

    Caches search results to avoid re-computing for repeated queries.
    Provides ~0ms response time for cache hits.
    """

    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or CacheConfig()
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _make_key(
        self,
        query: str,
        top_k: int,
        sources: list[str],
        fusion_method: str,
        **kwargs
    ) -> str:
        """
        Create cache key from query parameters.

        Uses hash of all parameters to create unique key.
        """
        # Normalize parameters
        sources_sorted = tuple(sorted(sources))
        kwargs_sorted = tuple(sorted(kwargs.items()))

        # Create composite key
        key_data = (query, top_k, sources_sorted, fusion_method, kwargs_sorted)
        key_str = str(key_data)

        # Hash for compact key
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(
        self,
        query: str,
        top_k: int,
        sources: list[str],
        fusion_method: str,
        **kwargs
    ) -> Optional[pd.DataFrame]:
        """
        Get cached results if available.

        Args:
            query: Query string
            top_k: Number of results
            sources: List of sources
            fusion_method: Fusion method used
            **kwargs: Additional parameters

        Returns:
            Cached DataFrame or None if not found
        """
        key = self._make_key(query, top_k, sources, fusion_method, **kwargs)

        if key in self.cache:
            # Move to end (mark as recently used)
            self.cache.move_to_end(key)
            self.hits += 1

            cached_data = self.cache[key]

            # Check TTL if configured
            if self.config.ttl_seconds is not None:
                import time
                age = time.time() - cached_data['timestamp']
                if age > self.config.ttl_seconds:
                    # Expired
                    del self.cache[key]
                    self.misses += 1
                    return None

            logger.debug(f"Cache hit for query: {query[:50]}...")
            return cached_data['results'].copy()

        self.misses += 1
        return None

    def put(
        self,
        query: str,
        top_k: int,
        sources: list[str],
        fusion_method: str,
        results: pd.DataFrame,
        **kwargs
    ) -> None:
        """
        Store results in cache.

        Args:
            query: Query string
            top_k: Number of results
            sources: List of sources
            fusion_method: Fusion method used
            results: Results DataFrame to cache
            **kwargs: Additional parameters
        """
        key = self._make_key(query, top_k, sources, fusion_method, **kwargs)

        # Store with timestamp
        import time
        self.cache[key] = {
            'results': results.copy(),
            'timestamp': time.time(),
            'query': query,
        }

        # Move to end (mark as recently used)
        self.cache.move_to_end(key)

        # Evict oldest if over max size
        if len(self.cache) > self.config.max_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            logger.debug(f"Cache evicted oldest entry (size: {len(self.cache)})")

    def clear(self) -> None:
        """Clear all cached results."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        logger.info("Cache cleared")

    def get_stats(self) -> dict:
        """Get cache statistics."""
        total_queries = self.hits + self.misses
        hit_rate = self.hits / total_queries if total_queries > 0 else 0

        return {
            'size': len(self.cache),
            'max_size': self.config.max_size,
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'total_queries': total_queries,
        }

    def save_to_disk(self, path: Optional[Path] = None) -> None:
        """
        Save cache to disk for persistence.

        Args:
            path: Path to save cache (overrides config)
        """
        save_path = path or self.config.persist_path

        if save_path is None:
            raise ValueError("No persist_path configured")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cache_data = {
            'cache': dict(self.cache),
            'hits': self.hits,
            'misses': self.misses,
        }

        with open(save_path, 'wb') as f:
            pickle.dump(cache_data, f)

        logger.info(f"Cache saved to {save_path} ({len(self.cache)} entries)")

    def load_from_disk(self, path: Optional[Path] = None) -> None:
        """
        Load cache from disk.

        Args:
            path: Path to load cache from (overrides config)
        """
        load_path = path or self.config.persist_path

        if load_path is None:
            raise ValueError("No persist_path configured")

        load_path = Path(load_path)

        if not load_path.exists():
            logger.warning(f"Cache file not found: {load_path}")
            return

        with open(load_path, 'rb') as f:
            cache_data = pickle.load(f)

        self.cache = OrderedDict(cache_data['cache'])
        self.hits = cache_data.get('hits', 0)
        self.misses = cache_data.get('misses', 0)

        logger.info(f"Cache loaded from {load_path} ({len(self.cache)} entries)")

    def warmup(self, queries: list[str], search_func: Any) -> None:
        """
        Pre-populate cache with common queries.

        Args:
            queries: List of queries to cache
            search_func: Function to call for each query (should return results)
        """
        logger.info(f"Warming up cache with {len(queries)} queries...")

        for query in queries:
            results = search_func(query)
            # Cache will be populated during search
            logger.debug(f"Cached: {query[:50]}...")

        logger.info(f"Cache warmed up. Size: {len(self.cache)}")
