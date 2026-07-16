"""
Helper Utilities Module

Common helper functions used across the RAG Document Assistant.
"""

import os
import time
import hashlib
import logging
from pathlib import Path
from typing import Any
from functools import wraps

logger = logging.getLogger(__name__)


def timer(func):
    """Decorator to measure and log function execution time."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info("%s executed in %.2f ms", func.__name__, elapsed)
        return result

    return wrapper


def get_file_hash(file_path: str | Path) -> str:
    """
    Compute MD5 hash of a file for change detection.

    Args:
        file_path: Path to the file.

    Returns:
        MD5 hex digest string.
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_file_size_mb(file_path: str | Path) -> float:
    """Get file size in megabytes."""
    return round(os.path.getsize(file_path) / (1024 * 1024), 2)


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length with a suffix.

    Args:
        text: Text to truncate.
        max_length: Maximum character length.
        suffix: Suffix to append when truncated.

    Returns:
        Truncated text string.
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"


def ensure_directory(path: str | Path) -> Path:
    """Create directory if it doesn't exist, return Path object."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def count_tokens_approx(text: str) -> int:
    """
    Approximate token count using whitespace splitting.

    This is a rough estimate — actual tokenization depends on the model.

    Args:
        text: Text to count tokens for.

    Returns:
        Approximate number of tokens.
    """
    return len(text.split())


def batch_list(items: list, batch_size: int) -> list[list]:
    """
    Split a list into batches.

    Args:
        items: List to split.
        batch_size: Size of each batch.

    Returns:
        List of batch lists.
    """
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def setup_logging(level: str = "INFO", log_file: str | None = None):
    """
    Configure logging for the application.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional file path for log output.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
