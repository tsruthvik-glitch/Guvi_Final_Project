"""
Tests for the DocumentChunker module.
"""

import pytest
from langchain_core.documents import Document

from src.chunker import DocumentChunker


class TestDocumentChunker:
    """Tests for DocumentChunker."""

    @pytest.fixture
    def sample_documents(self):
        """Create sample documents for testing."""
        return [
            {
                "text": "This is a test document. " * 50,
                "metadata": {"source": "test.pdf", "page": 1},
            },
            {
                "text": "Another document with different content. " * 30,
                "metadata": {"source": "test.pdf", "page": 2},
            },
        ]

    @pytest.fixture
    def chunker_default(self):
        """Create a default chunker."""
        return DocumentChunker(chunk_size=256, chunk_overlap=50)

    def test_init_default(self):
        """Test default initialization."""
        chunker = DocumentChunker()
        assert chunker.chunk_size == 512
        assert chunker.chunk_overlap == 100
        assert chunker.strategy == "recursive"

    def test_init_custom(self):
        """Test custom initialization."""
        chunker = DocumentChunker(
            chunk_size=256, chunk_overlap=50, strategy="semantic"
        )
        assert chunker.chunk_size == 256
        assert chunker.chunk_overlap == 50
        assert chunker.strategy == "semantic"

    def test_invalid_strategy(self):
        """Test that invalid strategy raises ValueError."""
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            DocumentChunker(strategy="invalid")

    def test_chunk_documents(self, chunker_default, sample_documents):
        """Test document chunking produces valid chunks."""
        chunks = chunker_default.chunk_documents(sample_documents)
        assert len(chunks) > 0
        assert all(isinstance(c, Document) for c in chunks)
        assert all(c.page_content for c in chunks)

    def test_chunk_metadata_preserved(self, chunker_default, sample_documents):
        """Test that source metadata is preserved in chunks."""
        chunks = chunker_default.chunk_documents(sample_documents)
        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "page" in chunk.metadata
            assert "chunk_index" in chunk.metadata
            assert "chunk_size" in chunk.metadata

    def test_chunk_text(self, chunker_default):
        """Test chunking a single text string."""
        text = "Hello world. " * 100
        chunks = chunker_default.chunk_text(text, metadata={"source": "test"})
        assert len(chunks) > 0
        assert all(c.metadata.get("source") == "test" for c in chunks)

    def test_chunk_sizes_within_bounds(self, sample_documents):
        """Test that chunk sizes respect the configured limit."""
        chunker = DocumentChunker(chunk_size=256, chunk_overlap=50)
        chunks = chunker.chunk_documents(sample_documents)
        for chunk in chunks:
            # Allow some tolerance for splitting at separators
            assert len(chunk.page_content) <= 256 * 1.5

    def test_compare_chunk_sizes(self, sample_documents):
        """Test chunk size comparison utility."""
        results = DocumentChunker.compare_chunk_sizes(
            sample_documents, sizes=[256, 512]
        )
        assert 256 in results
        assert 512 in results
        assert results[256]["num_chunks"] >= results[512]["num_chunks"]

    def test_get_config(self, chunker_default):
        """Test configuration retrieval."""
        config = chunker_default.get_config()
        assert config["chunk_size"] == 256
        assert config["chunk_overlap"] == 50
        assert config["strategy"] == "recursive"

    def test_empty_documents(self, chunker_default):
        """Test chunking with empty document list."""
        chunks = chunker_default.chunk_documents([])
        assert chunks == []

    def test_semantic_strategy(self, sample_documents):
        """Test semantic chunking strategy."""
        chunker = DocumentChunker(
            chunk_size=256, chunk_overlap=50, strategy="semantic"
        )
        chunks = chunker.chunk_documents(sample_documents)
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.metadata["chunk_strategy"] == "semantic"
