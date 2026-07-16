"""
Document Loader Module

Handles PDF document ingestion, text extraction, and metadata parsing.
Uses PyMuPDF (fitz) for reliable PDF text extraction.
"""

import io
import logging
from pathlib import Path
from typing import Any, Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Loads and extracts text content from PDF documents.

    Supports both file paths and Streamlit UploadedFile objects.
    Preserves page-level metadata for source attribution.
    """

    SUPPORTED_EXTENSIONS = {".pdf"}

    def __init__(self):
        """Initialize the DocumentLoader."""
        self._documents: list[dict[str, Any]] = []

    @property
    def documents(self) -> list[dict[str, Any]]:
        """Return all loaded documents."""
        return self._documents

    def load_pdf(self, file_path: str | Path) -> list[dict[str, Any]]:
        """
        Extract text from a PDF file on disk.

        Args:
            file_path: Path to the PDF file.

        Returns:
            List of dicts with keys: 'text', 'metadata' (source, page, total_pages, title).

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file is not a PDF.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        logger.info("Loading PDF: %s", file_path.name)
        doc = fitz.open(str(file_path))
        pages = self._extract_pages(doc, source_name=file_path.name)
        doc.close()

        self._documents.extend(pages)
        logger.info("Extracted %d pages from %s", len(pages), file_path.name)
        return pages

    def load_uploaded_file(self, uploaded_file: Any) -> list[dict[str, Any]]:
        """
        Extract text from a Streamlit UploadedFile object.

        Args:
            uploaded_file: Streamlit UploadedFile with .name and .read() methods.

        Returns:
            List of page dicts with text and metadata.
        """
        file_bytes = uploaded_file.read()
        file_name = getattr(uploaded_file, "name", "uploaded_document.pdf")

        logger.info("Loading uploaded file: %s", file_name)
        doc = fitz.open(stream=io.BytesIO(file_bytes), filetype="pdf")
        pages = self._extract_pages(doc, source_name=file_name)
        doc.close()

        self._documents.extend(pages)
        logger.info("Extracted %d pages from %s", len(pages), file_name)
        return pages

    def _extract_pages(
        self, doc: fitz.Document, source_name: str
    ) -> list[dict[str, Any]]:
        """
        Extract text and metadata from each page of a PDF document.

        Args:
            doc: A PyMuPDF Document object.
            source_name: Name of the source file.

        Returns:
            List of dicts, one per page with non-empty text.
        """
        pages = []
        total_pages = len(doc)
        title = self._extract_title(doc)

        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text("text")

            # Skip pages with no meaningful text
            if text and text.strip():
                pages.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": source_name,
                            "page": page_num + 1,
                            "total_pages": total_pages,
                            "title": title,
                        },
                    }
                )

        return pages

    def _extract_title(self, doc: fitz.Document) -> str:
        """
        Extract the document title from PDF metadata.

        Falls back to an empty string if no title metadata is present.
        """
        metadata = doc.metadata
        if metadata and metadata.get("title"):
            return metadata["title"]
        return ""

    def extract_metadata(self, file_path: str | Path) -> dict[str, Any]:
        """
        Extract metadata from a PDF file without loading all text.

        Args:
            file_path: Path to the PDF file.

        Returns:
            Dictionary with title, author, subject, page_count, creator, producer.
        """
        file_path = Path(file_path)
        doc = fitz.open(str(file_path))
        meta = doc.metadata or {}
        result = {
            "title": meta.get("title", ""),
            "author": meta.get("author", ""),
            "subject": meta.get("subject", ""),
            "page_count": len(doc),
            "creator": meta.get("creator", ""),
            "producer": meta.get("producer", ""),
            "file_name": file_path.name,
            "file_size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
        }
        doc.close()
        return result

    def clear(self):
        """Clear all loaded documents."""
        self._documents.clear()
        logger.info("Cleared all loaded documents.")
