"""
Evaluator Module

Provides evaluation metrics for assessing RAG pipeline quality:
context relevance, answer groundedness, response completeness, and latency.
"""

import logging
import time
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluates the quality of RAG pipeline outputs.

    Metrics:
    - Context Relevance: How relevant are the retrieved chunks to the query?
    - Answer Groundedness: Is the answer grounded in the retrieved context?
    - Response Completeness: Does the answer address the question?
    - Retrieval Precision: Proportion of retrieved chunks that are relevant.
    - Latency: End-to-end pipeline performance.
    """

    def __init__(self, embedding_manager=None):
        """
        Initialize the evaluator.

        Args:
            embedding_manager: Optional EmbeddingManager for semantic metrics.
        """
        self.embedding_manager = embedding_manager
        self._evaluation_results: list[dict[str, Any]] = []

    def evaluate_context_relevance(
        self,
        query: str,
        retrieved_chunks: list[str],
    ) -> dict[str, Any]:
        """
        Evaluate how relevant the retrieved chunks are to the query.

        Uses cosine similarity between query and chunk embeddings.

        Args:
            query: User query.
            retrieved_chunks: List of retrieved chunk texts.

        Returns:
            Dict with avg_relevance, min_relevance, max_relevance, scores.
        """
        if not self.embedding_manager or not retrieved_chunks:
            return {
                "avg_relevance": 0.0,
                "min_relevance": 0.0,
                "max_relevance": 0.0,
                "scores": [],
            }

        query_emb = self.embedding_manager.embed_query(query).reshape(1, -1)
        chunk_embs = self.embedding_manager.embed_texts(retrieved_chunks)

        similarities = cosine_similarity(query_emb, chunk_embs)[0]

        return {
            "avg_relevance": round(float(np.mean(similarities)), 4),
            "min_relevance": round(float(np.min(similarities)), 4),
            "max_relevance": round(float(np.max(similarities)), 4),
            "scores": [round(float(s), 4) for s in similarities],
        }

    def evaluate_groundedness(
        self,
        answer: str,
        context: str,
    ) -> dict[str, Any]:
        """
        Evaluate whether the answer is grounded in the retrieved context.

        Uses term overlap between answer and context as a proxy.

        Args:
            answer: Generated answer text.
            context: Retrieved context text.

        Returns:
            Dict with groundedness_score, overlapping_terms, answer_terms.
        """
        if not answer or not context:
            return {
                "groundedness_score": 0.0,
                "overlapping_terms": 0,
                "answer_terms": 0,
            }

        # Stop words to exclude
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "to", "of", "in", "for", "on", "with",
            "at", "by", "from", "as", "and", "but", "or", "not", "so",
            "if", "this", "that", "it", "its", "i", "you", "we", "they",
        }

        answer_terms = set(answer.lower().split()) - stop_words
        context_terms = set(context.lower().split()) - stop_words

        if not answer_terms:
            return {
                "groundedness_score": 1.0,
                "overlapping_terms": 0,
                "answer_terms": 0,
            }

        overlap = answer_terms & context_terms
        score = len(overlap) / len(answer_terms)

        return {
            "groundedness_score": round(score, 4),
            "overlapping_terms": len(overlap),
            "answer_terms": len(answer_terms),
        }

    def evaluate_completeness(
        self,
        query: str,
        answer: str,
    ) -> dict[str, Any]:
        """
        Evaluate whether the answer addresses the question.

        Uses semantic similarity between query and answer if embedding
        manager is available, otherwise falls back to keyword overlap.

        Args:
            query: User query.
            answer: Generated answer.

        Returns:
            Dict with completeness_score and method used.
        """
        if not answer:
            return {"completeness_score": 0.0, "method": "empty_answer"}

        if self.embedding_manager:
            query_emb = self.embedding_manager.embed_query(query).reshape(1, -1)
            answer_emb = self.embedding_manager.embed_query(answer).reshape(1, -1)
            score = float(cosine_similarity(query_emb, answer_emb)[0, 0])

            return {
                "completeness_score": round(score, 4),
                "method": "semantic_similarity",
            }

        # Fallback: keyword overlap
        query_terms = set(query.lower().split())
        answer_terms = set(answer.lower().split())
        overlap = len(query_terms & answer_terms) / max(len(query_terms), 1)

        return {
            "completeness_score": round(overlap, 4),
            "method": "keyword_overlap",
        }

    def evaluate_pipeline(
        self,
        query: str,
        retrieved_chunks: list[str],
        answer: str,
        context: str,
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        """
        Run all evaluation metrics on a single pipeline execution.

        Args:
            query: User query.
            retrieved_chunks: List of retrieved chunk texts.
            answer: Generated answer.
            context: Formatted context string.
            latency_ms: Pipeline execution time in milliseconds.

        Returns:
            Comprehensive evaluation dict.
        """
        relevance = self.evaluate_context_relevance(query, retrieved_chunks)
        groundedness = self.evaluate_groundedness(answer, context)
        completeness = self.evaluate_completeness(query, answer)

        result = {
            "query": query,
            "context_relevance": relevance,
            "groundedness": groundedness,
            "completeness": completeness,
            "latency_ms": round(latency_ms, 2),
            "num_chunks_retrieved": len(retrieved_chunks),
            "answer_length": len(answer),
        }

        self._evaluation_results.append(result)
        return result

    def get_aggregate_metrics(self) -> dict[str, Any]:
        """
        Compute aggregate metrics across all evaluations.

        Returns:
            Dict with average metrics across all recorded evaluations.
        """
        if not self._evaluation_results:
            return {"num_evaluations": 0}

        n = len(self._evaluation_results)
        avg_relevance = np.mean(
            [r["context_relevance"]["avg_relevance"] for r in self._evaluation_results]
        )
        avg_groundedness = np.mean(
            [r["groundedness"]["groundedness_score"] for r in self._evaluation_results]
        )
        avg_completeness = np.mean(
            [r["completeness"]["completeness_score"] for r in self._evaluation_results]
        )
        avg_latency = np.mean(
            [r["latency_ms"] for r in self._evaluation_results]
        )

        return {
            "num_evaluations": n,
            "avg_context_relevance": round(float(avg_relevance), 4),
            "avg_groundedness": round(float(avg_groundedness), 4),
            "avg_completeness": round(float(avg_completeness), 4),
            "avg_latency_ms": round(float(avg_latency), 2),
        }

    def clear(self):
        """Clear all recorded evaluation results."""
        self._evaluation_results.clear()
