"""
RAG Graph Module (LangGraph)

Implements a self-corrective RAG workflow using LangGraph's StateGraph.
Includes document grading, hallucination checking, and re-retrieval.
"""

import logging
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

from .embeddings import EmbeddingManager
from .vector_store import VectorStoreManager
from .retriever import DocumentRetriever
from .generator import AnswerGenerator
from .prompt_templates import PromptTemplates

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    """State definition for the RAG graph."""

    question: str
    documents: list[dict[str, Any]]
    context: str
    generation: str
    sources: list[dict[str, Any]]
    retry_count: int
    max_retries: int
    grade_pass: bool
    hallucination_pass: bool


class RAGGraph:
    """
    LangGraph-based self-corrective RAG workflow.

    Implements a state machine with the following nodes:
    1. retrieve - Fetch relevant document chunks
    2. grade_documents - Assess document relevance
    3. generate - Generate answer from context
    4. check_hallucination - Verify answer is grounded

    Conditional edges allow re-retrieval if documents aren't relevant
    or regeneration if hallucination is detected.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        generator: AnswerGenerator,
        top_k: int = 5,
        max_retries: int = 2,
    ):
        """
        Initialize the RAG Graph.

        Args:
            embedding_manager: For query embedding.
            vector_store: FAISS vector store.
            generator: LLM answer generator.
            top_k: Number of chunks to retrieve.
            max_retries: Maximum retry attempts for re-retrieval.
        """
        self.retriever = DocumentRetriever(
            embedding_manager=embedding_manager,
            vector_store=vector_store,
            top_k=top_k,
        )
        self.generator = generator
        self.max_retries = max_retries
        self._graph = self._build_graph()

        logger.info("RAGGraph initialized with max_retries=%d", max_retries)

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine."""
        workflow = StateGraph(GraphState)

        # Add nodes
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("grade_documents", self._grade_documents_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("check_hallucination", self._check_hallucination_node)

        # Set entry point
        workflow.set_entry_point("retrieve")

        # Add edges
        workflow.add_edge("retrieve", "grade_documents")

        # Conditional edge: grade → generate or re-retrieve
        workflow.add_conditional_edges(
            "grade_documents",
            self._decide_after_grading,
            {
                "generate": "generate",
                "re_retrieve": "retrieve",
                "end_no_docs": END,
            },
        )

        workflow.add_edge("generate", "check_hallucination")

        # Conditional edge: hallucination check → end or regenerate
        workflow.add_conditional_edges(
            "check_hallucination",
            self._decide_after_hallucination,
            {
                "accept": END,
                "regenerate": "generate",
            },
        )

        return workflow.compile()

    def _retrieve_node(self, state: GraphState) -> dict:
        """Retrieve relevant documents for the question."""
        question = state["question"]
        retry_count = state.get("retry_count", 0)

        logger.info("Retrieve node: query='%s...', retry=%d", question[:50], retry_count)

        # Use broader retrieval on retries
        top_k_multiplier = 1 + retry_count
        results = self.retriever.retrieve(
            question, top_k=5 * top_k_multiplier
        )

        sources = DocumentRetriever.get_source_citations(results)

        return {
            "documents": results,
            "sources": sources,
            "retry_count": retry_count + 1,
        }

    def _grade_documents_node(self, state: GraphState) -> dict:
        """Grade retrieved documents for relevance."""
        question = state["question"]
        documents = state.get("documents", [])

        if not documents:
            return {"grade_pass": False, "documents": []}

        # Simple relevance grading: use keyword overlap + score threshold
        relevant_docs = []
        query_terms = set(question.lower().split())

        for doc_result in documents:
            doc = doc_result["document"]
            content_lower = doc.page_content.lower()
            score = doc_result.get("score", 0)

            # Check keyword overlap
            content_terms = set(content_lower.split())
            overlap = len(query_terms & content_terms)

            # Consider relevant if good score or keyword overlap
            if score > 0.3 or overlap >= 2:
                relevant_docs.append(doc_result)

        grade_pass = len(relevant_docs) > 0

        logger.info(
            "Grade node: %d/%d documents passed relevance check",
            len(relevant_docs),
            len(documents),
        )

        return {
            "documents": relevant_docs if relevant_docs else documents[:3],
            "grade_pass": grade_pass,
        }

    def _generate_node(self, state: GraphState) -> dict:
        """Generate answer from retrieved context."""
        question = state["question"]
        documents = state.get("documents", [])

        context = DocumentRetriever.format_context(documents, include_metadata=True)

        result = self.generator.generate(
            query=question,
            context=context,
            prompt_template=PromptTemplates.QA_PROMPT,
        )

        logger.info("Generate node: produced %d char answer", len(result["answer"]))

        return {
            "generation": result["answer"],
            "context": context,
        }

    def _check_hallucination_node(self, state: GraphState) -> dict:
        """Check if the generated answer is grounded in the context."""
        generation = state.get("generation", "")
        context = state.get("context", "")

        if not generation or not context:
            return {"hallucination_pass": True}

        # Simple hallucination check: verify key terms from the answer
        # appear in the context
        answer_terms = set(generation.lower().split())
        context_terms = set(context.lower().split())

        # Remove common stop words for meaningful comparison
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "shall",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "as", "into", "through", "during", "before", "after", "and",
            "but", "or", "nor", "not", "so", "yet", "both", "either",
            "neither", "each", "every", "all", "any", "few", "more",
            "most", "other", "some", "such", "no", "only", "own", "same",
            "than", "too", "very", "just", "because", "if", "when", "this",
            "that", "these", "those", "it", "its", "i", "you", "he", "she",
            "we", "they", "me", "him", "her", "us", "them", "my", "your",
        }

        meaningful_answer_terms = answer_terms - stop_words
        meaningful_context_terms = context_terms - stop_words

        if not meaningful_answer_terms:
            return {"hallucination_pass": True}

        overlap_ratio = len(
            meaningful_answer_terms & meaningful_context_terms
        ) / len(meaningful_answer_terms)

        hallucination_pass = overlap_ratio > 0.3

        logger.info(
            "Hallucination check: overlap_ratio=%.2f, pass=%s",
            overlap_ratio,
            hallucination_pass,
        )

        return {"hallucination_pass": hallucination_pass}

    def _decide_after_grading(self, state: GraphState) -> str:
        """Decide whether to generate or re-retrieve after grading."""
        grade_pass = state.get("grade_pass", False)
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", self.max_retries)

        if grade_pass:
            return "generate"
        elif retry_count < max_retries:
            logger.info("Documents not relevant. Re-retrieving (attempt %d)...", retry_count)
            return "re_retrieve"
        else:
            logger.warning("Max retries reached. Generating with available docs.")
            return "generate"

    def _decide_after_hallucination(self, state: GraphState) -> str:
        """Decide whether to accept or regenerate after hallucination check."""
        hallucination_pass = state.get("hallucination_pass", True)
        retry_count = state.get("retry_count", 0)

        if hallucination_pass or retry_count > self.max_retries:
            return "accept"
        else:
            logger.info("Hallucination detected. Regenerating...")
            return "regenerate"

    def query(self, question: str) -> dict[str, Any]:
        """
        Run the full self-corrective RAG graph for a question.

        Args:
            question: User's natural language question.

        Returns:
            Dict with 'answer', 'sources', 'context', 'hallucination_pass'.
        """
        initial_state: GraphState = {
            "question": question,
            "documents": [],
            "context": "",
            "generation": "",
            "sources": [],
            "retry_count": 0,
            "max_retries": self.max_retries,
            "grade_pass": False,
            "hallucination_pass": False,
        }

        # Run the graph
        final_state = self._graph.invoke(initial_state)

        return {
            "answer": final_state.get("generation", "Could not generate an answer."),
            "sources": final_state.get("sources", []),
            "context": final_state.get("context", ""),
            "hallucination_pass": final_state.get("hallucination_pass", False),
            "retries_used": final_state.get("retry_count", 0),
        }
