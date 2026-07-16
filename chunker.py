"""
Document Chunker Module

Provides multiple chunking strategies for splitting documents into
manageable, semantically meaningful chunks for embedding and retrieval.
"""

import logging
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentChunker:
    """
    Splits preprocessed documents into chunks using configurable strategies.

    Supports:
    - Recursive character splitting (default, uses LangChain splitter)
    - Semantic chunking (sentence-based grouping)
    - Configurable chunk sizes and overlaps for comparison experiments
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        strategy: str = "recursive",
    ):
        """
        Initialize the DocumentChunker.

        Args:
            chunk_size: Target chunk size in characters.
            chunk_overlap: Overlap between consecutive chunks in characters.
            strategy: Chunking strategy - 'recursive' or 'semantic'.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

        # Initialize the appropriate splitter
        self._splitter = self._create_splitter()

    def _create_splitter(self) -> RecursiveCharacterTextSplitter:
        """Create the text splitter based on the chosen strategy."""
        if self.strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""],
                is_separator_regex=False,
            )
        elif self.strategy == "semantic":
            # Semantic chunking: use sentence boundaries as primary separators
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
                is_separator_regex=False,
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")

    def chunk_documents(
        self, documents: list[dict[str, Any]]
    ) -> list[Document]:
        """
        Split a list of document pages into chunks.

        Each chunk preserves the source metadata (file name, page number)
        and adds chunk-specific metadata (chunk index, chunk size).

        Args:
            documents: List of page dicts with 'text' and 'metadata' keys.

        Returns:
            List of LangChain Document objects with text and metadata.
        """
        all_chunks: list[Document] = []
        chunk_index = 0

        for doc in documents:
            text = doc["text"]
            metadata = doc.get("metadata", {})

            # Split the text
            text_chunks = self._splitter.split_text(text)

            for chunk_text in text_chunks:
                chunk_metadata = {
                    **metadata,
                    "chunk_index": chunk_index,
                    "chunk_size": len(chunk_text),
                    "chunk_strategy": self.strategy,
                    "target_chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                }

                all_chunks.append(
                    Document(page_content=chunk_text, metadata=chunk_metadata)
                )
                chunk_index += 1

        logger.info(
            "Chunked %d documents into %d chunks (strategy=%s, size=%d, overlap=%d)",
            len(documents),
            len(all_chunks),
            self.strategy,
            self.chunk_size,
            self.chunk_overlap,
        )
        return all_chunks

    def chunk_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        """
        Split a single text string into chunks.

        Args:
            text: Text to split.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of LangChain Document objects.
        """
        metadata = metadata or {}
        text_chunks = self._splitter.split_text(text)

        return [
            Document(
                page_content=chunk,
                metadata={
                    **metadata,
                    "chunk_index": i,
                    "chunk_size": len(chunk),
                    "chunk_strategy": self.strategy,
                },
            )
            for i, chunk in enumerate(text_chunks)
        ]

    @staticmethod
    def compare_chunk_sizes(
        documents: list[dict[str, Any]],
        sizes: list[int] | None = None,
        overlap_ratio: float = 0.2,
    ) -> dict[int, dict[str, Any]]:
        """
        Compare chunking results across different chunk sizes.

        Args:
            documents: List of document page dicts.
            sizes: List of chunk sizes to compare. Defaults to [256, 512, 1024].
            overlap_ratio: Overlap as a fraction of chunk_size.

        Returns:
            Dictionary mapping chunk_size to stats (num_chunks, avg_size, min_size, max_size).
        """
        if sizes is None:
            sizes = [256, 512, 1024]

        results = {}
        for size in sizes:
            overlap = int(size * overlap_ratio)
            chunker = DocumentChunker(chunk_size=size, chunk_overlap=overlap)
            chunks = chunker.chunk_documents(documents)

            chunk_lengths = [len(c.page_content) for c in chunks]
            results[size] = {
                "num_chunks": len(chunks),
                "avg_chunk_size": (
                    round(sum(chunk_lengths) / len(chunk_lengths), 1)
                    if chunk_lengths
                    else 0
                ),
                "min_chunk_size": min(chunk_lengths) if chunk_lengths else 0,
                "max_chunk_size": max(chunk_lengths) if chunk_lengths else 0,
                "overlap": overlap,
            }

        return results

    def get_config(self) -> dict[str, Any]:
        """Return the current chunker configuration."""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "strategy": self.strategy,
        }
