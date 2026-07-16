"""
Tests for the DocumentRetriever module.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from src.retriever import DocumentRetriever


class TestDocumentRetriever:
    """Tests for DocumentRetriever."""

    @pytest.fixture
    def mock_embedding_manager(self):
        """Create a mock embedding manager."""
        mock = MagicMock()
        mock.embed_query.return_value = np.random.rand(384).astype(np.float32)
        mock.dimension = 384
        return mock

    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store with search results."""
        mock = MagicMock()
        mock.is_initialized = True
        mock.search.return_value = [
            {
                "document": Document(
                    page_content="This is about annual revenue growth.",
                    metadata={"source": "report.pdf", "page": 5},
                ),
                "score": 0.85,
                "rank": 1,
            },
            {
                "document": Document(
                    page_content="The company reported profits in Q3.",
                    metadata={"source": "report.pdf", "page": 12},
                ),
                "score": 0.72,
                "rank": 2,
            },
            {
                "document": Document(
                    page_content="Market expansion into new regions.",
                    metadata={"source": "strategy.pdf", "page": 3},
                ),
                "score": 0.65,
                "rank": 3,
            },
        ]
        return mock

    @pytest.fixture
    def retriever(self, mock_embedding_manager, mock_vector_store):
        """Create a retriever with mocked dependencies."""
        return DocumentRetriever(
            embedding_manager=mock_embedding_manager,
            vector_store=mock_vector_store,
            top_k=5,
        )

    def test_retrieve(self, retriever, mock_embedding_manager, mock_vector_store):
        """Test basic retrieval."""
        results = retriever.retrieve("What is the annual revenue?")
        assert len(results) == 3
        mock_embedding_manager.embed_query.assert_called_once()
        mock_vector_store.search.assert_called_once()

    def test_retrieve_with_reranking(self, retriever):
        """Test retrieval with reranking."""
        results = retriever.retrieve_with_reranking(
            "revenue growth", initial_k=20, final_k=3
        )
        assert len(results) <= 3
        # Check that rerank_score is added
        for r in results:
            assert "rerank_score" in r

    def test_format_context(self):
        """Test context formatting."""
        results = [
            {
                "document": Document(
                    page_content="Test content here.",
                    metadata={"source": "test.pdf", "page": 1},
                ),
                "score": 0.9,
            },
        ]
        context = DocumentRetriever.format_context(results)
        assert "test.pdf" in context
        assert "Test content here." in context
        assert "0.900" in context

    def test_format_context_without_metadata(self):
        """Test context formatting without metadata."""
        results = [
            {
                "document": Document(
                    page_content="Just the content.",
                    metadata={"source": "test.pdf", "page": 1},
                ),
                "score": 0.9,
            },
        ]
        context = DocumentRetriever.format_context(
            results, include_metadata=False
        )
        assert "test.pdf" not in context
        assert "Just the content." in context

    def test_format_context_max_length(self):
        """Test context truncation at max length."""
        results = [
            {
                "document": Document(
                    page_content="A" * 5000,
                    metadata={"source": "test.pdf", "page": 1},
                ),
                "score": 0.9,
            },
        ]
        context = DocumentRetriever.format_context(
            results, max_context_length=100
        )
        assert len(context) <= 200  # Allow for header

    def test_format_context_empty(self):
        """Test formatting with no results."""
        context = DocumentRetriever.format_context([])
        assert "No relevant documents found" in context

    def test_get_source_citations(self):
        """Test source citation extraction."""
        results = [
            {
                "document": Document(
                    page_content="Content 1",
                    metadata={"source": "report.pdf", "page": 5},
                ),
                "score": 0.9,
            },
            {
                "document": Document(
                    page_content="Content 2",
                    metadata={"source": "report.pdf", "page": 5},
                ),
                "score": 0.8,
            },
            {
                "document": Document(
                    page_content="Content 3",
                    metadata={"source": "strategy.pdf", "page": 1},
                ),
                "score": 0.7,
            },
        ]
        citations = DocumentRetriever.get_source_citations(results)
        # Should deduplicate by (source, page)
        assert len(citations) == 2
        assert citations[0]["source"] == "report.pdf"
        assert citations[1]["source"] == "strategy.pdf"
