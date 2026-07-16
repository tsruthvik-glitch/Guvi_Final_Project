"""
Prompt Templates Module

Defines reusable prompt templates for various RAG tasks
using LangChain PromptTemplate and ChatPromptTemplate.
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate


class PromptTemplates:
    """
    Collection of prompt templates for the RAG pipeline.

    Provides templates for Q&A, summarization, comparison,
    and citation-aware answering.
    """

    # ==========================================
    # Standard Question-Answering
    # ==========================================
    QA_TEMPLATE = """You are an intelligent document assistant. Answer the user's question
based ONLY on the provided context from the uploaded documents. If the answer cannot
be found in the context, say "I could not find the answer in the uploaded documents."

Context:
{context}

Question: {question}

Instructions:
- Answer based solely on the provided context
- Be concise but thorough
- If you quote from the context, indicate the source
- If the context is insufficient, acknowledge it honestly

Answer:"""

    QA_PROMPT = PromptTemplate(
        template=QA_TEMPLATE,
        input_variables=["context", "question"],
    )

    # ==========================================
    # Summarization
    # ==========================================
    SUMMARIZE_TEMPLATE = """You are an intelligent document assistant. Provide a clear
and concise summary of the following document content.

Content:
{context}

Instructions:
- Capture the key points and main ideas
- Organize the summary logically
- Keep it concise but comprehensive
- Use bullet points for multiple key points

Summary:"""

    SUMMARIZE_PROMPT = PromptTemplate(
        template=SUMMARIZE_TEMPLATE,
        input_variables=["context"],
    )

    # ==========================================
    # Comparison
    # ==========================================
    COMPARE_TEMPLATE = """You are an intelligent document assistant. Compare and contrast
the information from the following document sections.

Context:
{context}

Question: {question}

Instructions:
- Identify similarities and differences
- Present findings in a structured format
- Reference specific sections when possible
- Provide a balanced analysis

Comparison:"""

    COMPARE_PROMPT = PromptTemplate(
        template=COMPARE_TEMPLATE,
        input_variables=["context", "question"],
    )

    # ==========================================
    # Citation-Aware Answering
    # ==========================================
    CITE_TEMPLATE = """You are an intelligent document assistant. Answer the user's question
based on the provided context. Include citations referencing the source documents.

Context:
{context}

Question: {question}

Instructions:
- Answer based solely on the provided context
- Include citations in the format [Source: filename, Page: X] after relevant statements
- If multiple sources support a claim, cite all of them
- If the answer cannot be found, state so clearly

Answer with Citations:"""

    CITE_PROMPT = PromptTemplate(
        template=CITE_TEMPLATE,
        input_variables=["context", "question"],
    )

    # ==========================================
    # Conversational Q&A (with chat history)
    # ==========================================
    CONVERSATIONAL_TEMPLATE = """You are an intelligent document assistant engaged in a
conversation. Use the chat history and context to provide helpful answers.

Chat History:
{chat_history}

Context from Documents:
{context}

Current Question: {question}

Instructions:
- Consider the conversation history for context
- Answer based on the document context provided
- If referring to previous messages, be specific
- Stay grounded in the provided document context

Answer:"""

    CONVERSATIONAL_PROMPT = PromptTemplate(
        template=CONVERSATIONAL_TEMPLATE,
        input_variables=["chat_history", "context", "question"],
    )

    # ==========================================
    # Document Grading (for LangGraph)
    # ==========================================
    GRADE_DOCUMENT_TEMPLATE = """You are a grader assessing the relevance of a retrieved
document chunk to a user question.

Retrieved Document:
{document}

User Question: {question}

Give a binary score of 'yes' or 'no' to indicate whether the document is relevant
to the question. Provide only 'yes' or 'no' as your answer.

Relevant:"""

    GRADE_DOCUMENT_PROMPT = PromptTemplate(
        template=GRADE_DOCUMENT_TEMPLATE,
        input_variables=["document", "question"],
    )

    # ==========================================
    # Hallucination Check (for LangGraph)
    # ==========================================
    HALLUCINATION_CHECK_TEMPLATE = """You are a grader assessing whether an LLM's answer
is grounded in the provided facts.

Facts from Documents:
{documents}

LLM Answer:
{generation}

Give a binary score of 'yes' or 'no'. 'yes' means the answer is grounded in the facts.
Provide only 'yes' or 'no' as your answer.

Grounded:"""

    HALLUCINATION_CHECK_PROMPT = PromptTemplate(
        template=HALLUCINATION_CHECK_TEMPLATE,
        input_variables=["documents", "generation"],
    )

    # ==========================================
    # Chat Prompt Templates (for Chat Models)
    # ==========================================
    CHAT_QA_PROMPT = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an intelligent document assistant. Answer questions "
                "based ONLY on the provided context. If the answer is not in the "
                "context, say so honestly.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    @classmethod
    def get_prompt(cls, prompt_type: str = "qa") -> PromptTemplate:
        """
        Get a prompt template by type.

        Args:
            prompt_type: One of 'qa', 'summarize', 'compare', 'cite',
                        'conversational', 'grade', 'hallucination'.

        Returns:
            The corresponding PromptTemplate.

        Raises:
            ValueError: If prompt_type is not recognized.
        """
        prompts = {
            "qa": cls.QA_PROMPT,
            "summarize": cls.SUMMARIZE_PROMPT,
            "compare": cls.COMPARE_PROMPT,
            "cite": cls.CITE_PROMPT,
            "conversational": cls.CONVERSATIONAL_PROMPT,
            "grade": cls.GRADE_DOCUMENT_PROMPT,
            "hallucination": cls.HALLUCINATION_CHECK_PROMPT,
        }

        if prompt_type not in prompts:
            raise ValueError(
                f"Unknown prompt type: {prompt_type}. "
                f"Available: {list(prompts.keys())}"
            )

        return prompts[prompt_type]

    @classmethod
    def list_available(cls) -> list[str]:
        """List all available prompt template types."""
        return ["qa", "summarize", "compare", "cite", "conversational", "grade", "hallucination"]
