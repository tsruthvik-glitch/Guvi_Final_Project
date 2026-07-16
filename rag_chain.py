"""
RAG Chain Module (LangChain)

Implements the RAG pipeline using LangChain's RetrievalQA
and ConversationalRetrievalChain patterns.
"""

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from .embeddings import EmbeddingManager
from .vector_store import VectorStoreManager
from .retriever import DocumentRetriever
from .generator import AnswerGenerator
from .prompt_templates import PromptTemplates

logger = logging.getLogger(__name__)


class RAGChain:
    """
    LangChain-based RAG pipeline.

    Orchestrates the full retrieve-and-generate workflow:
    Query → Embed → Search → Retrieve → Format Context → Generate Answer
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        generator: AnswerGenerator,
        top_k: int = 5,
        use_reranking: bool = True,
    ):
        """
        Initialize the RAG Chain.

        Args:
            embedding_manager: For query embedding.
            vector_store: FAISS vector store with indexed documents.
            generator: LLM answer generator.
            top_k: Number of chunks to retrieve.
            use_reranking: Whether to use two-stage reranking.
        """
        self.retriever = DocumentRetriever(
            embedding_manager=embedding_manager,
            vector_store=vector_store,
            top_k=top_k,
        )
        self.generator = generator
        self.use_reranking = use_reranking
        self._chat_history: list[dict[str, str]] = []

        logger.info(
            "RAGChain initialized (top_k=%d, reranking=%s)",
            top_k,
            use_reranking,
        )

    def query(
        self,
        question: str,
        prompt_type: str = "qa",
    ) -> dict[str, Any]:
        """
        Run the full RAG pipeline for a single question.

        Args:
            question: User's natural language question.
            prompt_type: Prompt template type ('qa', 'cite', 'compare').

        Returns:
            Dict with 'answer', 'sources', 'context', 'num_chunks_retrieved'.
        """
        # Step 1: Retrieve relevant chunks
        if self.use_reranking:
            results = self.retriever.retrieve_with_reranking(question)
        else:
            results = self.retriever.retrieve(question)

        if not results:
            return {
                "answer": "I could not find relevant information in the uploaded documents.",
                "sources": [],
                "context": "",
                "num_chunks_retrieved": 0,
            }

        # Step 2: Format context
        context = DocumentRetriever.format_context(results, include_metadata=True)

        # Step 3: Get source citations
        sources = DocumentRetriever.get_source_citations(results)

        # Step 4: Generate answer
        prompt = PromptTemplates.get_prompt(prompt_type)
        result = self.generator.generate(
            query=question,
            context=context,
            prompt_template=prompt,
        )

        # Step 5: Update chat history
        self._chat_history.append(
            {"question": question, "answer": result["answer"]}
        )

        return {
            "answer": result["answer"],
            "sources": sources,
            "context": context,
            "num_chunks_retrieved": len(results),
            "backend": result.get("backend", "unknown"),
            "model": result.get("model", "unknown"),
        }

    def conversational_query(self, question: str) -> dict[str, Any]:
        """
        Run the RAG pipeline with conversation history context.

        Args:
            question: User's follow-up question.

        Returns:
            Dict with answer, sources, and context.
        """
        # Retrieve relevant chunks
        if self.use_reranking:
            results = self.retriever.retrieve_with_reranking(question)
        else:
            results = self.retriever.retrieve(question)

        context = DocumentRetriever.format_context(results, include_metadata=True)
        sources = DocumentRetriever.get_source_citations(results)

        # Format chat history
        history_text = ""
        for turn in self._chat_history[-5:]:  # Keep last 5 turns
            history_text += f"User: {turn['question']}\nAssistant: {turn['answer']}\n\n"

        # Use conversational prompt
        prompt = PromptTemplates.CONVERSATIONAL_PROMPT
        formatted = prompt.format(
            chat_history=history_text or "No previous conversation.",
            context=context,
            question=question,
        )

        # Generate
        try:
            if self.generator.backend == "huggingface":
                response = self.generator.llm.invoke(formatted)
                answer = response if isinstance(response, str) else str(response)
            else:
                response = self.generator.llm.invoke(formatted)
                answer = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            answer = f"Error: {str(e)}"

        # Update history
        self._chat_history.append({"question": question, "answer": answer.strip()})

        return {
            "answer": answer.strip(),
            "sources": sources,
            "context": context,
            "num_chunks_retrieved": len(results),
        }

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self._chat_history.clear()
        logger.info("Conversation history cleared.")

    def get_history(self) -> list[dict[str, str]]:
        """Return the conversation history."""
        return self._chat_history.copy()
