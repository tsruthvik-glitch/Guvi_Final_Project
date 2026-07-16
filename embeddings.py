"""
Embedding Manager Module

Manages embedding model loading and text-to-vector conversion
using open-source sentence-transformers models.
"""

import logging
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages embedding generation using sentence-transformers.

    Default model: all-MiniLM-L6-v2 (384 dimensions, fast, high quality).
    Supports batch embedding for documents and single embedding for queries.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the EmbeddingManager.

        Args:
            model_name: HuggingFace model name for sentence-transformers.
        """
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._dimension: int | None = None
        logger.info("EmbeddingManager initialized with model: %s", model_name)

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model."""
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(
                "Model loaded. Embedding dimension: %d", self._dimension
            )
        return self._model

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimension is None:
            _ = self.model  # Trigger lazy loading
        return self._dimension  # type: ignore[return-value]

    def embed_documents(
        self,
        documents: list[Document],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of document chunks.

        Args:
            documents: List of LangChain Document objects.
            batch_size: Batch size for encoding.
            show_progress: Whether to show a progress bar.

        Returns:
            NumPy array of shape (n_documents, embedding_dim).
        """
        texts = [doc.page_content for doc in documents]
        logger.info("Embedding %d document chunks...", len(texts))

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        logger.info("Generated embeddings with shape: %s", embeddings.shape)
        return embeddings

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of raw text strings.

        Args:
            texts: List of text strings.
            batch_size: Batch size for encoding.
            show_progress: Whether to show a progress bar.

        Returns:
            NumPy array of shape (n_texts, embedding_dim).
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query string.

        Args:
            query: User query text.

        Returns:
            NumPy array of shape (embedding_dim,).
        """
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding[0]

    def get_info(self) -> dict[str, Any]:
        """Return model information."""
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "loaded": self._model is not None,
        }
