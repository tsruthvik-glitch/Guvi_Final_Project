"""
Observability Module (Langfuse)

Provides optional tracing and monitoring for the RAG pipeline.
Tracks retrieval latency, generation time, token usage, and prompt/response pairs.
"""

import logging
import time
from typing import Any
from functools import wraps

logger = logging.getLogger(__name__)


class LangfuseTracer:
    """
    Optional Langfuse integration for RAG pipeline observability.

    Tracks:
    - Retrieval latency and number of results
    - Generation time and token usage
    - Prompt/response pairs
    - Pipeline end-to-end metrics

    Can be enabled/disabled via configuration. When disabled, all
    operations are no-ops.
    """

    def __init__(
        self,
        public_key: str = "",
        secret_key: str = "",
        host: str = "https://cloud.langfuse.com",
        enabled: bool = False,
    ):
        """
        Initialize the Langfuse tracer.

        Args:
            public_key: Langfuse public key.
            secret_key: Langfuse secret key.
            host: Langfuse server host URL.
            enabled: Whether tracing is active.
        """
        self.enabled = enabled and bool(public_key) and bool(secret_key)
        self._client = None
        self._trace = None

        if self.enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=public_key,
                    secret_key=secret_key,
                    host=host,
                )
                logger.info("Langfuse tracing enabled at %s", host)
            except ImportError:
                logger.warning("langfuse package not installed. Tracing disabled.")
                self.enabled = False
            except Exception as e:
                logger.warning("Langfuse initialization failed: %s. Tracing disabled.", e)
                self.enabled = False
        else:
            logger.info("Langfuse tracing disabled.")

    def start_trace(self, name: str, metadata: dict | None = None):
        """
        Start a new trace for a pipeline execution.

        Args:
            name: Trace name (e.g., 'rag_query').
            metadata: Additional metadata to attach.
        """
        if not self.enabled or not self._client:
            return None

        try:
            self._trace = self._client.trace(
                name=name,
                metadata=metadata or {},
            )
            return self._trace
        except Exception as e:
            logger.warning("Failed to start trace: %s", e)
            return None

    def log_retrieval(
        self,
        query: str,
        num_results: int,
        latency_ms: float,
        top_scores: list[float] | None = None,
    ):
        """
        Log a retrieval event.

        Args:
            query: User query.
            num_results: Number of results returned.
            latency_ms: Retrieval latency in milliseconds.
            top_scores: Similarity scores of top results.
        """
        if not self.enabled or not self._trace:
            return

        try:
            self._trace.span(
                name="retrieval",
                input={"query": query},
                output={
                    "num_results": num_results,
                    "top_scores": top_scores or [],
                },
                metadata={"latency_ms": latency_ms},
            )
        except Exception as e:
            logger.warning("Failed to log retrieval: %s", e)

    def log_generation(
        self,
        prompt: str,
        response: str,
        latency_ms: float,
        model: str = "",
        backend: str = "",
    ):
        """
        Log a generation event.

        Args:
            prompt: The formatted prompt sent to the LLM.
            response: The LLM's response.
            latency_ms: Generation latency in milliseconds.
            model: Model name used.
            backend: Backend used (huggingface, openai, google).
        """
        if not self.enabled or not self._trace:
            return

        try:
            self._trace.generation(
                name="llm_generation",
                input=prompt,
                output=response,
                model=model,
                metadata={
                    "latency_ms": latency_ms,
                    "backend": backend,
                },
            )
        except Exception as e:
            logger.warning("Failed to log generation: %s", e)

    def end_trace(self, output: dict | None = None):
        """End the current trace."""
        if not self.enabled or not self._trace:
            return

        try:
            if output:
                self._trace.update(output=output)
        except Exception as e:
            logger.warning("Failed to end trace: %s", e)
        finally:
            self._trace = None

    def flush(self):
        """Flush any pending events to Langfuse."""
        if self.enabled and self._client:
            try:
                self._client.flush()
            except Exception as e:
                logger.warning("Failed to flush Langfuse events: %s", e)


class MetricsCollector:
    """
    Simple in-memory metrics collector for pipeline performance tracking.
    Always available, regardless of Langfuse configuration.
    """

    def __init__(self):
        """Initialize the metrics collector."""
        self._metrics: list[dict[str, Any]] = []

    def record(
        self,
        event: str,
        latency_ms: float,
        metadata: dict | None = None,
    ):
        """
        Record a metric event.

        Args:
            event: Event name (e.g., 'retrieval', 'generation', 'pipeline').
            latency_ms: Event duration in milliseconds.
            metadata: Additional event data.
        """
        self._metrics.append(
            {
                "event": event,
                "latency_ms": round(latency_ms, 2),
                "timestamp": time.time(),
                **(metadata or {}),
            }
        )

    def get_metrics(self) -> list[dict[str, Any]]:
        """Return all recorded metrics."""
        return self._metrics.copy()

    def get_summary(self) -> dict[str, Any]:
        """Return a summary of recorded metrics."""
        if not self._metrics:
            return {"total_events": 0}

        events_by_type: dict[str, list[float]] = {}
        for m in self._metrics:
            event = m["event"]
            if event not in events_by_type:
                events_by_type[event] = []
            events_by_type[event].append(m["latency_ms"])

        summary = {"total_events": len(self._metrics)}
        for event, latencies in events_by_type.items():
            summary[event] = {
                "count": len(latencies),
                "avg_ms": round(sum(latencies) / len(latencies), 2),
                "min_ms": round(min(latencies), 2),
                "max_ms": round(max(latencies), 2),
            }

        return summary

    def clear(self):
        """Clear all recorded metrics."""
        self._metrics.clear()
