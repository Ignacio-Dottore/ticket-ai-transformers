"""
Vector Indexing Module

Builds and manages FAISS indexes for efficient similarity search over embeddings.
Supports multiple embedding sources (docs, tickets, comments).
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("FAISS not available. Install with: pip install faiss-cpu or faiss-gpu")


logger = logging.getLogger(__name__)


@dataclass
class IndexConfig:
    """Configuration for vector index building."""
    index_type: Literal["flat", "ivf", "hnsw"] = "flat"
    metric: Literal["l2", "ip"] = "ip"  # inner product for normalized vectors
    nlist: int = 100  # for IVF index
    nprobe: int = 10  # for IVF search
    ef_search: int = 64  # for HNSW
    ef_construction: int = 40  # for HNSW
    use_gpu: bool = False


class VectorIndex:
    """
    Vector index for efficient similarity search.

    Supports multiple index types:
    - flat: Exact search (slower but accurate)
    - ivf: Inverted file index (faster, approximate)
    - hnsw: Hierarchical navigable small world (fast, accurate)
    """

    def __init__(
        self,
        dimension: int,
        config: Optional[IndexConfig] = None,
    ):
        if not FAISS_AVAILABLE:
            raise ImportError(
                "FAISS is required for vector indexing. "
                "Install with: pip install faiss-cpu (or faiss-gpu)"
            )

        self.dimension = dimension
        self.config = config or IndexConfig()
        self.index = None
        self.metadata = None
        self.source_type = None  # "docs", "tickets", or "comments"

    def build(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        source_type: str,
    ) -> None:
        """
        Build the vector index from embeddings.

        Args:
            embeddings: (N, D) array of embeddings
            metadata: DataFrame with record metadata
            source_type: Type of source ("docs", "tickets", "comments")
        """
        logger.info(f"Building {self.config.index_type} index for {len(embeddings):,} {source_type}")

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} doesn't match "
                f"index dimension {self.dimension}"
            )

        # Ensure embeddings are contiguous and float32
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))

        # Build index based on type
        if self.config.index_type == "flat":
            self.index = self._build_flat_index(embeddings)
        elif self.config.index_type == "ivf":
            self.index = self._build_ivf_index(embeddings)
        elif self.config.index_type == "hnsw":
            self.index = self._build_hnsw_index(embeddings)
        else:
            raise ValueError(f"Unknown index type: {self.config.index_type}")

        # Move to GPU if requested
        if self.config.use_gpu and faiss.get_num_gpus() > 0:
            logger.info("Moving index to GPU")
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        self.metadata = metadata
        self.source_type = source_type

        logger.info(f"Index built successfully: {self.index.ntotal:,} vectors")

    def _build_flat_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Build exact search index."""
        if self.config.metric == "l2":
            index = faiss.IndexFlatL2(self.dimension)
        else:  # inner product
            index = faiss.IndexFlatIP(self.dimension)

        index.add(embeddings)
        return index

    def _build_ivf_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Build IVF (inverted file) index for approximate search."""
        # Quantizer for clustering
        if self.config.metric == "l2":
            quantizer = faiss.IndexFlatL2(self.dimension)
            index = faiss.IndexIVFFlat(
                quantizer,
                self.dimension,
                self.config.nlist,
                faiss.METRIC_L2,
            )
        else:
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFFlat(
                quantizer,
                self.dimension,
                self.config.nlist,
                faiss.METRIC_INNER_PRODUCT,
            )

        # Train and add vectors
        logger.info(f"Training IVF index with {self.config.nlist} clusters...")
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = self.config.nprobe

        return index

    def _build_hnsw_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Build HNSW index for fast approximate search."""
        index = faiss.IndexHNSWFlat(self.dimension, 32)
        index.hnsw.efConstruction = self.config.ef_construction
        index.hnsw.efSearch = self.config.ef_search

        index.add(embeddings)
        return index

    def search(
        self,
        query_vectors: np.ndarray,
        k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Search for nearest neighbors.

        Args:
            query_vectors: (N_queries, D) array of query embeddings
            k: Number of neighbors to return

        Returns:
            distances: (N_queries, k) array of distances
            indices: (N_queries, k) array of indices
            metadata: DataFrame with metadata for retrieved items
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")

        # Ensure query is contiguous and float32
        query_vectors = np.ascontiguousarray(query_vectors.astype(np.float32))

        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)

        # Search
        distances, indices = self.index.search(query_vectors, k)

        # Get metadata for results
        result_metadata = []
        for query_idx in range(len(query_vectors)):
            query_results = []
            for rank, idx in enumerate(indices[query_idx]):
                if idx == -1:  # No result found
                    continue
                meta = self.metadata.iloc[idx].to_dict()
                meta['rank'] = rank
                meta['distance'] = float(distances[query_idx, rank])
                meta['score'] = float(1 - distances[query_idx, rank])  # similarity score
                query_results.append(meta)
            result_metadata.extend(query_results)

        return distances, indices, pd.DataFrame(result_metadata)

    def save(self, index_path: Path, metadata_path: Path, config_path: Path) -> None:
        """Save index, metadata, and config to disk."""
        if self.index is None:
            raise RuntimeError("No index to save")

        # Save index
        if self.config.use_gpu:
            # Move back to CPU for saving
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            faiss.write_index(cpu_index, str(index_path))
        else:
            faiss.write_index(self.index, str(index_path))

        # Save metadata
        self.metadata.to_parquet(metadata_path, index=False)

        # Save config
        config_dict = {
            "dimension": self.dimension,
            "index_type": self.config.index_type,
            "metric": self.config.metric,
            "nlist": self.config.nlist,
            "nprobe": self.config.nprobe,
            "ef_search": self.config.ef_search,
            "ef_construction": self.config.ef_construction,
            "use_gpu": self.config.use_gpu,
            "source_type": self.source_type,
            "num_vectors": self.index.ntotal,
        }

        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        logger.info(f"Saved index to {index_path}")
        logger.info(f"Saved metadata to {metadata_path}")
        logger.info(f"Saved config to {config_path}")

    @classmethod
    def load(
        cls,
        index_path: Path,
        metadata_path: Path,
        config_path: Path,
        use_mmap: bool = False,
        metadata_columns: Optional[list[str]] = None,
    ) -> "VectorIndex":
        """
        Load index, metadata, and config from disk.

        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata parquet
            config_path: Path to config JSON
            use_mmap: If True, use memory-mapped loading (slower but less RAM)
            metadata_columns: If provided, only load these metadata columns (saves RAM)

        Returns:
            Loaded VectorIndex instance
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is required. Install with: pip install faiss-cpu")

        # Load config
        with open(config_path) as f:
            config_dict = json.load(f)

        dimension = config_dict["dimension"]
        index_config = IndexConfig(
            index_type=config_dict["index_type"],
            metric=config_dict["metric"],
            nlist=config_dict["nlist"],
            nprobe=config_dict["nprobe"],
            ef_search=config_dict["ef_search"],
            ef_construction=config_dict["ef_construction"],
            use_gpu=config_dict.get("use_gpu", False),
        )

        # Create instance
        vector_index = cls(dimension=dimension, config=index_config)

        # Load index
        if use_mmap:
            # Memory-mapped loading: slower search but much less RAM
            logger.info("Loading index with memory mapping (lower RAM usage)")
            io_flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
            vector_index.index = faiss.read_index(str(index_path), io_flags)
        else:
            vector_index.index = faiss.read_index(str(index_path))

        # Load metadata (optionally with column filtering)
        if metadata_columns:
            logger.info(f"Loading only {len(metadata_columns)} metadata columns")
            vector_index.metadata = pd.read_parquet(metadata_path, columns=metadata_columns)
        else:
            vector_index.metadata = pd.read_parquet(metadata_path)

        vector_index.source_type = config_dict.get("source_type")

        # Move to GPU if requested
        if index_config.use_gpu and faiss.get_num_gpus() > 0:
            logger.info("Moving loaded index to GPU")
            res = faiss.StandardGpuResources()
            vector_index.index = faiss.index_cpu_to_gpu(res, 0, vector_index.index)

        logger.info(f"Loaded index with {vector_index.index.ntotal:,} vectors")

        return vector_index
