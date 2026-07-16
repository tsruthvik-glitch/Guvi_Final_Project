"""
Vector Store Manager Module

Manages FAISS vector index creation, persistence, search, and updates.
Stores document metadata alongside embeddings for source attribution.
"""

import logging
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages a FAISS vector store for document embeddings.

    Supports creating, saving, loading, searching, and updating
    a FAISS index. Maintains a parallel metadata store for source attribution.
    """

    def __init__(self, dimension: int = 384):
        """
        Initialize the VectorStoreManager.

        Args:
            dimension: Embedding vector dimension (384 for all-MiniLM-L6-v2).
        """
        self.dimension = dimension
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[Document] = []
        self._is_initialized = False

    @property
    def is_initialized(self) -> bool:
        """Check if the vector store has been created or loaded."""
        return self._is_initialized and self._index is not None

    @property
    def total_documents(self) -> int:
        """Return the number of documents in the store."""
        return len(self._documents)

    def create_index(
        self,
        embeddings: np.ndarray,
        documents: list[Document],
    ) -> None:
        """
        Create a FAISS index from embeddings and associated documents.

        Uses IndexFlatIP (inner product) for cosine similarity search
        (embeddings must be L2-normalized).

        Args:
            embeddings: NumPy array of shape (n, dimension).
            documents: List of LangChain Document objects (same order as embeddings).

        Raises:
            ValueError: If embeddings shape doesn't match dimension or document count.
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, "
                f"got {embeddings.shape[1]}"
            )
        if embeddings.shape[0] != len(documents):
            raise ValueError(
                f"Count mismatch: {embeddings.shape[0]} embeddings vs "
                f"{len(documents)} documents"
            )

        # Create FAISS index (Inner Product for cosine similarity with normalized vectors)
        self._index = faiss.IndexFlatIP(self.dimension)
        self._index.add(embeddings.astype(np.float32))
        self._documents = list(documents)
        self._is_initialized = True

        logger.info(
            "Created FAISS index with %d vectors (dim=%d)",
            self._index.ntotal,
            self.dimension,
        )

    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: list[Document],
    ) -> None:
        """
        Add new documents to an existing index.

        Args:
            embeddings: New embedding vectors.
            documents: Corresponding document objects.
        """
        if not self.is_initialized:
            self.create_index(embeddings, documents)
            return

        self._index.add(embeddings.astype(np.float32))  # type: ignore[union-attr]
        self._documents.extend(documents)

        logger.info(
            "Added %d vectors to index. Total: %d",
            len(documents),
            self._index.ntotal,  # type: ignore[union-attr]
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Search the FAISS index for the most similar documents.

        Args:
            query_embedding: Query vector of shape (dimension,).
            top_k: Number of results to return.
            score_threshold: Minimum similarity score to include.

        Returns:
            List of dicts with 'document', 'score', and 'rank' keys,
            sorted by descending similarity.
        """
        if not self.is_initialized:
            logger.warning("Vector store not initialized. Returning empty results.")
            return []

        # Reshape query for FAISS
        query = query_embedding.reshape(1, -1).astype(np.float32)

        # Search
        scores, indices = self._index.search(query, min(top_k, self._index.ntotal))  # type: ignore[union-attr]

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(self._documents):
                continue
            if score < score_threshold:
                continue

            results.append(
                {
                    "document": self._documents[idx],
                    "score": float(score),
                    "rank": rank + 1,
                }
            )

        logger.info(
            "Search returned %d results (top_k=%d, threshold=%.2f)",
            len(results),
            top_k,
            score_threshold,
        )
        return results

    def save_index(self, directory: str | Path) -> None:
        """
        Save the FAISS index and metadata to disk.

        Args:
            directory: Directory path to save the index files.
        """
        if not self.is_initialized:
            raise RuntimeError("No index to save. Create or load an index first.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "faiss_index.bin"
        metadata_path = directory / "metadata.pkl"

        # Save FAISS index
        faiss.write_index(self._index, str(index_path))  # type: ignore[arg-type]

        # Save document metadata
        with open(metadata_path, "wb") as f:
            pickle.dump(self._documents, f)

        logger.info("Saved index (%d vectors) to %s", self._index.ntotal, directory)  # type: ignore[union-attr]

    def load_index(self, directory: str | Path) -> bool:
        """
        Load a FAISS index and metadata from disk.

        Args:
            directory: Directory path containing the index files.

        Returns:
            True if successfully loaded, False if files don't exist.
        """
        directory = Path(directory)
        index_path = directory / "faiss_index.bin"
        metadata_path = directory / "metadata.pkl"

        if not index_path.exists() or not metadata_path.exists():
            logger.warning("Index files not found in %s", directory)
            return False

        # Load FAISS index
        self._index = faiss.read_index(str(index_path))

        # Load document metadata
        with open(metadata_path, "rb") as f:
            self._documents = pickle.load(f)

        self.dimension = self._index.d
        self._is_initialized = True

        logger.info(
            "Loaded index with %d vectors (dim=%d) from %s",
            self._index.ntotal,
            self.dimension,
            directory,
        )
        return True

    def delete_index(self, directory: str | Path | None = None) -> None:
        """
        Delete the in-memory index and optionally remove disk files.

        Args:
            directory: If provided, also delete the saved index files.
        """
        self._index = None
        self._documents = []
        self._is_initialized = False

        if directory:
            directory = Path(directory)
            for file_name in ["faiss_index.bin", "metadata.pkl"]:
                file_path = directory / file_name
                if file_path.exists():
                    file_path.unlink()

        logger.info("Deleted vector store index.")

    def get_stats(self) -> dict[str, Any]:
        """Return statistics about the vector store."""
        if not self.is_initialized:
            return {"initialized": False, "total_vectors": 0}

        sources = set()
        for doc in self._documents:
            sources.add(doc.metadata.get("source", "unknown"))

        return {
            "initialized": True,
            "total_vectors": self._index.ntotal,  # type: ignore[union-attr]
            "dimension": self.dimension,
            "total_documents": len(self._documents),
            "unique_sources": list(sources),
        }
