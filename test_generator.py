"""
Tests for the AnswerGenerator module.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.generator import AnswerGenerator


class TestAnswerGenerator:
    """Tests for AnswerGenerator."""

    def test_init_default(self):
        """Test default initialization (huggingface backend)."""
        gen = AnswerGenerator()
        assert gen.backend == "huggingface"
        assert gen.model_name == "google/flan-t5-base"
        assert gen.temperature == 0.3
        assert gen.max_tokens == 512

    def test_init_openai(self):
        """Test OpenAI backend initialization."""
        gen = AnswerGenerator(backend="openai", api_key="test-key")
        assert gen.backend == "openai"
        assert gen.model_name == "gpt-3.5-turbo"
        assert gen.api_key == "test-key"

    def test_init_google(self):
        """Test Google backend initialization."""
        gen = AnswerGenerator(backend="google", api_key="test-key")
        assert gen.backend == "google"
        assert gen.model_name == "gemini-1.5-flash"

    def test_init_custom_model(self):
        """Test custom model name."""
        gen = AnswerGenerator(
            backend="openai",
            model_name="gpt-4",
            api_key="test-key",
        )
        assert gen.model_name == "gpt-4"

    def test_unsupported_backend(self):
        """Test that unsupported backend raises ValueError."""
        gen = AnswerGenerator(backend="unsupported")
        with pytest.raises(ValueError, match="Unsupported backend"):
            _ = gen.llm

    def test_openai_without_key(self):
        """Test that OpenAI without API key raises ValueError."""
        gen = AnswerGenerator(backend="openai")
        with pytest.raises(ValueError, match="API key is required"):
            _ = gen.llm

    def test_google_without_key(self):
        """Test that Google without API key raises ValueError."""
        gen = AnswerGenerator(backend="google")
        with pytest.raises(ValueError, match="API key is required"):
            _ = gen.llm

    def test_get_info(self):
        """Test info retrieval."""
        gen = AnswerGenerator(backend="huggingface")
        info = gen.get_info()
        assert info["backend"] == "huggingface"
        assert info["model"] == "google/flan-t5-base"
        assert info["temperature"] == 0.3
        assert info["loaded"] is False

    @patch("src.generator.AnswerGenerator._create_huggingface_llm")
    def test_generate(self, mock_create):
        """Test answer generation with mocked LLM."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = "The revenue grew by 15%."
        mock_create.return_value = mock_llm

        gen = AnswerGenerator(backend="huggingface")
        result = gen.generate(
            query="What was the revenue growth?",
            context="The company reported 15% revenue growth in 2024.",
        )

        assert "answer" in result
        assert "backend" in result
        assert result["backend"] == "huggingface"

    @patch("src.generator.AnswerGenerator._create_huggingface_llm")
    def test_generate_error_handling(self, mock_create):
        """Test that generation errors are handled gracefully."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("Model error")
        mock_create.return_value = mock_llm

        gen = AnswerGenerator(backend="huggingface")
        result = gen.generate(
            query="test",
            context="test context",
        )

        assert "Error" in result["answer"]

    @patch("src.generator.AnswerGenerator._create_huggingface_llm")
    def test_summarize(self, mock_create):
        """Test summarization."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = "Summary of the document."
        mock_create.return_value = mock_llm

        gen = AnswerGenerator(backend="huggingface")
        result = gen.summarize("Long document text here.")

        assert "answer" in result
        assert result["backend"] == "huggingface"
