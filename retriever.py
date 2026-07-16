"""
Document Retriever Module

Retrieves and ranks relevant document chunks from the vector store
based on a user query. Handles context formatting for LLM input.
"""

import logging
from typing import Any

import numpy as np
from langchain_core.documents import Document

from .embeddings import EmbeddingManager
from .vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """
    Retrieves relevant document chunks for a given query.

    Combines embedding-based similarity search with optional reranking
    and context formatting for downstream LLM generation.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ):
        """
        Initialize the DocumentRetriever.

        Args:
            embedding_manager: Instance for generating query embeddings.
            vector_store: Instance containing the document index.
            top_k: Number of chunks to retrieve.
            score_threshold: Minimum similarity score threshold.
        """
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant document chunks for a query.

        Args:
            query: User's natural language query.
            top_k: Override for number of results. Uses instance default if None.
            score_threshold: Override for score threshold. Uses instance default if None.

        Returns:
            List of result dicts with 'document', 'score', 'rank' keys.
        """
        k = top_k or self.top_k
        threshold = score_threshold if score_threshold is not None else self.score_threshold

        # Generate query embedding
        query_embedding = self.embedding_manager.embed_query(query)

        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
            score_threshold=threshold,
        )

        logger.info(
            "Retrieved %d chunks for query: '%s...'",
            len(results),
            query[:50],
        )
        return results

    def retrieve_with_reranking(
        self,
        query: str,
        initial_k: int = 20,
        final_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve with a larger initial set and rerank for better precision.

        Uses a two-stage approach:
        1. Retrieve initial_k candidates from FAISS
        2. Rerank by combining similarity score with keyword overlap

        Args:
            query: User query.
            initial_k: Number of initial candidates to retrieve.
            final_k: Number of results after reranking. Defaults to self.top_k.

        Returns:
            Reranked list of result dicts.
        """
        final_k = final_k or self.top_k

        # Stage 1: Retrieve a broad set of candidates
        candidates = self.retrieve(query, top_k=initial_k, score_threshold=0.0)

        if not candidates:
            return []

        # Stage 2: Rerank with keyword overlap bonus
        query_terms = set(query.lower().split())
        for candidate in candidates:
            content = candidate["document"].page_content.lower()
            content_terms = set(content.split())
            overlap = len(query_terms & content_terms)
            # Combine semantic score with keyword overlap bonus
            candidate["rerank_score"] = (
                candidate["score"] * 0.7 + (overlap / max(len(query_terms), 1)) * 0.3
            )

        # Sort by reranked score
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Update ranks
        for i, candidate in enumerate(candidates[:final_k]):
            candidate["rank"] = i + 1

        logger.info(
            "Reranked %d candidates → %d results", len(candidates), final_k
        )
        return candidates[:final_k]

    @staticmethod
    def format_context(
        results: list[dict[str, Any]],
        include_metadata: bool = True,
        max_context_length: int = 4000,
    ) -> str:
        """
        Format retrieved chunks into a context string for the LLM.

        Args:
            results: List of retrieval result dicts.
            include_metadata: Whether to include source info in context.
            max_context_length: Maximum character length for the context.

        Returns:
            Formatted context string.
        """
        if not results:
            return "No relevant documents found."

        context_parts = []
        current_length = 0

        for result in results:
            doc: Document = result["document"]
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            score = result.get("score", 0)

            if include_metadata:
                header = f"[Source: {source}, Page: {page}, Relevance: {score:.3f}]"
                chunk_text = f"{header}\n{doc.page_content}"
            else:
                chunk_text = doc.page_content

            # Check if adding this chunk exceeds the limit
            if current_length + len(chunk_text) > max_context_length:
                remaining = max_context_length - current_length
                if remaining > 100:  # Only add if meaningful space remains
                    chunk_text = chunk_text[:remaining] + "..."
                    context_parts.append(chunk_text)
                break

            context_parts.append(chunk_text)
            current_length += len(chunk_text) + 4  # +4 for separator

        return "\n\n---\n\n".join(context_parts)

    @staticmethod
    def get_source_citations(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Extract source citations from retrieval results.

        Args:
            results: List of retrieval result dicts.

        Returns:
            List of citation dicts with source, page, and relevance score.
        """
        citations = []
        seen = set()

        for result in results:
            doc = result["document"]
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            key = (source, page)

            if key not in seen:
                seen.add(key)
                citations.append(
                    {
                        "source": source,
                        "page": page,
                        "relevance_score": round(result.get("score", 0), 4),
                    }
                )

        return citations
