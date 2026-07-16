"""
Answer Generator Module

Handles LLM-based answer generation from retrieved context.
Supports multiple backends: HuggingFace (local), OpenAI, and Google Gemini.
"""

import logging
from typing import Any

from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Generates answers using an LLM given retrieved context and a user query.

    Supports three backends:
    - 'huggingface': Local model via HuggingFace Transformers (free, no API key)
    - 'openai': OpenAI GPT models (requires OPENAI_API_KEY)
    - 'google': Google Gemini models (requires GOOGLE_API_KEY)
    """

    def __init__(
        self,
        backend: str = "huggingface",
        model_name: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ):
        """
        Initialize the AnswerGenerator.

        Args:
            backend: LLM backend - 'huggingface', 'openai', or 'google'.
            model_name: Model name override. Uses defaults per backend if None.
            api_key: API key for OpenAI or Google backends.
            temperature: Sampling temperature (0.0-1.0).
            max_tokens: Maximum tokens to generate.
        """
        self.backend = backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._llm = None

        # Set default model names
        defaults = {
            "huggingface": "google/flan-t5-base",
            "openai": "gpt-3.5-turbo",
            "google": "gemini-1.5-flash",
        }
        self.model_name = model_name or defaults.get(backend, defaults["huggingface"])
        self.api_key = api_key

        logger.info(
            "AnswerGenerator initialized: backend=%s, model=%s",
            self.backend,
            self.model_name,
        )

    @property
    def llm(self):
        """Lazy-load the LLM based on the selected backend."""
        if self._llm is None:
            self._llm = self._create_llm()
        return self._llm

    def _create_llm(self):
        """Create the LLM instance based on the backend."""
        if self.backend == "huggingface":
            return self._create_huggingface_llm()
        elif self.backend == "openai":
            return self._create_openai_llm()
        elif self.backend == "google":
            return self._create_google_llm()
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _create_huggingface_llm(self):
        """Create a HuggingFace pipeline LLM."""
        from langchain_huggingface import HuggingFacePipeline
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

        logger.info("Loading HuggingFace model: %s", self.model_name)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
        )

        return HuggingFacePipeline(pipeline=pipe)

    def _create_openai_llm(self):
        """Create an OpenAI LLM."""
        from langchain_openai import ChatOpenAI

        if not self.api_key:
            raise ValueError("OpenAI API key is required for the 'openai' backend.")

        return ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def _create_google_llm(self):
        """Create a Google Gemini LLM."""
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not self.api_key:
            raise ValueError("Google API key is required for the 'google' backend.")

        return ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=self.api_key,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )

    def generate(
        self,
        query: str,
        context: str,
        prompt_template: PromptTemplate | None = None,
    ) -> dict[str, Any]:
        """
        Generate an answer given a query and retrieved context.

        Args:
            query: User's question.
            context: Formatted context from retrieved documents.
            prompt_template: Custom prompt template. Uses default QA template if None.

        Returns:
            Dict with 'answer', 'backend', 'model' keys.
        """
        from .prompt_templates import PromptTemplates

        if prompt_template is None:
            prompt_template = PromptTemplates.QA_PROMPT

        # Format the prompt
        formatted_prompt = prompt_template.format(
            context=context, question=query
        )

        # Generate response
        try:
            if self.backend == "huggingface":
                response = self.llm.invoke(formatted_prompt)
                answer = response if isinstance(response, str) else str(response)
            else:
                # Chat models return AIMessage
                response = self.llm.invoke(formatted_prompt)
                answer = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error("Generation failed: %s", e)
            answer = f"Error generating response: {str(e)}"

        return {
            "answer": answer.strip(),
            "backend": self.backend,
            "model": self.model_name,
            "query": query,
        }

    def generate_with_citations(
        self,
        query: str,
        context: str,
    ) -> dict[str, Any]:
        """
        Generate an answer with source citations.

        Args:
            query: User's question.
            context: Formatted context with source metadata.

        Returns:
            Dict with 'answer', 'backend', 'model' keys.
        """
        from .prompt_templates import PromptTemplates

        return self.generate(
            query=query,
            context=context,
            prompt_template=PromptTemplates.CITE_PROMPT,
        )

    def summarize(self, context: str) -> dict[str, Any]:
        """
        Summarize the given context.

        Args:
            context: Text content to summarize.

        Returns:
            Dict with 'answer', 'backend', 'model' keys.
        """
        from .prompt_templates import PromptTemplates

        prompt = PromptTemplates.SUMMARIZE_PROMPT
        formatted = prompt.format(context=context)

        try:
            if self.backend == "huggingface":
                response = self.llm.invoke(formatted)
                answer = response if isinstance(response, str) else str(response)
            else:
                response = self.llm.invoke(formatted)
                answer = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error("Summarization failed: %s", e)
            answer = f"Error during summarization: {str(e)}"

        return {
            "answer": answer.strip(),
            "backend": self.backend,
            "model": self.model_name,
        }

    def get_info(self) -> dict[str, Any]:
        """Return generator configuration info."""
        return {
            "backend": self.backend,
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "loaded": self._llm is not None,
        }
