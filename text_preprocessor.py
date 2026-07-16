"""
Text Preprocessor Module

Cleans and normalizes extracted text from PDF documents.
Removes noise, fixes encoding issues, and segments text by sections.
"""

import re
import logging
import unicodedata
from typing import Any

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Preprocesses raw text extracted from PDF documents.

    Handles common PDF extraction artifacts: extra whitespace, encoding
    issues, repetitive headers/footers, and section segmentation.
    """

    # Default patterns for common header/footer elements
    DEFAULT_HEADER_FOOTER_PATTERNS = [
        r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$",          # "Page 1 of 10"
        r"^\s*-\s*\d+\s*-\s*$",                         # "- 5 -"
        r"^\s*\d+\s*$",                                  # Standalone page numbers
        r"^\s*Confidential\s*$",                         # Confidentiality markers
        r"^\s*DRAFT\s*$",                                # Draft markers
        r"^\s*©.*\d{4}.*$",                              # Copyright lines
    ]

    # Patterns that indicate section headings
    SECTION_HEADING_PATTERNS = [
        r"^(?:Chapter|Section|Part)\s+\d+",              # "Chapter 1", "Section 2"
        r"^\d+\.\s+[A-Z]",                               # "1. Introduction"
        r"^\d+\.\d+\s+[A-Z]",                            # "1.1 Overview"
        r"^[A-Z][A-Z\s]{3,}$",                           # ALL CAPS HEADINGS
        r"^(?:Introduction|Conclusion|Summary|Abstract)", # Common section titles
        r"^(?:Table of Contents|References|Bibliography)",
        r"^(?:Executive Summary|Overview|Background)",
    ]

    def __init__(
        self,
        header_footer_patterns: list[str] | None = None,
        min_line_length: int = 3,
    ):
        """
        Initialize the TextPreprocessor.

        Args:
            header_footer_patterns: Custom regex patterns for headers/footers.
            min_line_length: Minimum character count for a line to be kept.
        """
        self.header_footer_patterns = (
            header_footer_patterns or self.DEFAULT_HEADER_FOOTER_PATTERNS
        )
        self.min_line_length = min_line_length
        self._compiled_hf_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.header_footer_patterns
        ]
        self._compiled_section_patterns = [
            re.compile(p, re.MULTILINE) for p in self.SECTION_HEADING_PATTERNS
        ]

    def clean_text(self, text: str) -> str:
        """
        Clean raw extracted text.

        Operations performed:
        1. Normalize Unicode characters
        2. Fix common encoding artifacts
        3. Remove excessive whitespace
        4. Normalize line breaks
        5. Remove null bytes and control characters

        Args:
            text: Raw text extracted from PDF.

        Returns:
            Cleaned text string.
        """
        if not text:
            return ""

        # Normalize Unicode (NFC form)
        text = unicodedata.normalize("NFC", text)

        # Remove null bytes and non-printable control characters (keep newlines/tabs)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # Fix common PDF extraction artifacts
        text = text.replace("\u2019", "'")   # Right single quote → apostrophe
        text = text.replace("\u2018", "'")   # Left single quote
        text = text.replace("\u201c", '"')   # Left double quote
        text = text.replace("\u201d", '"')   # Right double quote
        text = text.replace("\u2013", "-")   # En dash
        text = text.replace("\u2014", "-")   # Em dash
        text = text.replace("\u2026", "...")  # Ellipsis
        text = text.replace("\ufeff", "")    # BOM
        text = text.replace("\xa0", " ")     # Non-breaking space

        # Fix hyphenated words split across lines
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

        # Normalize multiple spaces to single space (preserve newlines)
        text = re.sub(r"[^\S\n]+", " ", text)

        # Normalize multiple newlines to maximum of two
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        return text.strip()

    def remove_headers_footers(
        self, text: str, custom_patterns: list[str] | None = None
    ) -> str:
        """
        Remove repetitive header and footer lines from text.

        Args:
            text: Text to process.
            custom_patterns: Additional regex patterns to match.

        Returns:
            Text with headers/footers removed.
        """
        patterns = self._compiled_hf_patterns.copy()
        if custom_patterns:
            patterns.extend([re.compile(p, re.IGNORECASE) for p in custom_patterns])

        lines = text.split("\n")
        filtered_lines = []
        for line in lines:
            if any(pattern.match(line.strip()) for pattern in patterns):
                continue
            filtered_lines.append(line)

        return "\n".join(filtered_lines)

    def segment_by_sections(self, text: str) -> list[dict[str, str]]:
        """
        Segment text into sections based on heading patterns.

        Args:
            text: Full document text.

        Returns:
            List of dicts with 'heading' and 'content' keys.
        """
        lines = text.split("\n")
        sections: list[dict[str, str]] = []
        current_heading = "Document Start"
        current_content: list[str] = []

        for line in lines:
            is_heading = any(
                pattern.match(line.strip()) for pattern in self._compiled_section_patterns
            )
            if is_heading and line.strip():
                # Save previous section
                if current_content:
                    sections.append(
                        {
                            "heading": current_heading,
                            "content": "\n".join(current_content).strip(),
                        }
                    )
                current_heading = line.strip()
                current_content = []
            else:
                current_content.append(line)

        # Save the last section
        if current_content:
            sections.append(
                {
                    "heading": current_heading,
                    "content": "\n".join(current_content).strip(),
                }
            )

        return [s for s in sections if s["content"]]

    def preprocess_documents(
        self, documents: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Apply full preprocessing pipeline to a list of document pages.

        Args:
            documents: List of page dicts from DocumentLoader.

        Returns:
            Preprocessed document list with cleaned text.
        """
        preprocessed = []
        for doc in documents:
            cleaned = self.clean_text(doc["text"])
            cleaned = self.remove_headers_footers(cleaned)

            if cleaned and len(cleaned) >= self.min_line_length:
                preprocessed.append(
                    {"text": cleaned, "metadata": doc["metadata"].copy()}
                )

        logger.info(
            "Preprocessed %d documents → %d after filtering",
            len(documents),
            len(preprocessed),
        )
        return preprocessed
