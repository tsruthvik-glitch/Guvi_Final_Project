"""
Chunk Size Comparison Module

Compares retrieval quality across different chunk sizes (256, 512, 1024).
Generates comparison tables and visualizations.
"""

import logging
from typing import Any

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

from src.chunker import DocumentChunker
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager
from evaluation.evaluator import RAGEvaluator

logger = logging.getLogger(__name__)


def compare_chunk_sizes(
    documents: list[dict[str, Any]],
    test_queries: list[str],
    chunk_sizes: list[int] | None = None,
    overlap_ratio: float = 0.2,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    output_dir: str = "data/processed",
) -> pd.DataFrame:
    """
    Compare retrieval quality across different chunk sizes.

    For each chunk size:
    1. Chunk the documents
    2. Create embeddings and FAISS index
    3. Run test queries and evaluate retrieval quality

    Args:
        documents: List of document page dicts.
        test_queries: List of test questions.
        chunk_sizes: Chunk sizes to compare. Defaults to [256, 512, 1024].
        overlap_ratio: Overlap as fraction of chunk_size.
        embedding_model: Embedding model name.
        output_dir: Directory for output files.

    Returns:
        DataFrame with comparison results.
    """
    if chunk_sizes is None:
        chunk_sizes = [256, 512, 1024]

    embedding_manager = EmbeddingManager(model_name=embedding_model)
    evaluator = RAGEvaluator(embedding_manager=embedding_manager)

    results = []

    for chunk_size in chunk_sizes:
        overlap = int(chunk_size * overlap_ratio)
        logger.info(
            "Testing chunk_size=%d, overlap=%d", chunk_size, overlap
        )

        # Step 1: Chunk documents
        chunker = DocumentChunker(
            chunk_size=chunk_size, chunk_overlap=overlap
        )
        chunks = chunker.chunk_documents(documents)

        # Step 2: Create embeddings
        embeddings = embedding_manager.embed_documents(chunks)

        # Step 3: Create FAISS index
        vector_store = VectorStoreManager(dimension=embedding_manager.dimension)
        vector_store.create_index(embeddings, chunks)

        # Step 4: Evaluate each test query
        for query in test_queries:
            query_emb = embedding_manager.embed_query(query)
            search_results = vector_store.search(query_emb, top_k=5)

            retrieved_texts = [r["document"].page_content for r in search_results]
            scores = [r["score"] for r in search_results]

            eval_result = evaluator.evaluate_context_relevance(
                query, retrieved_texts
            )

            results.append(
                {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "query": query,
                    "num_chunks_total": len(chunks),
                    "num_retrieved": len(search_results),
                    "avg_retrieval_score": (
                        round(sum(scores) / len(scores), 4) if scores else 0
                    ),
                    "avg_context_relevance": eval_result["avg_relevance"],
                    "max_context_relevance": eval_result["max_relevance"],
                }
            )

    df = pd.DataFrame(results)

    logger.info("Chunk size comparison complete.")
    return df


def generate_comparison_report(df: pd.DataFrame, output_path: str = "data/processed"):
    """
    Generate a visual comparison report from chunk size comparison results.

    Args:
        df: DataFrame from compare_chunk_sizes().
        output_path: Directory to save the report files.
    """
    from pathlib import Path

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Summary statistics by chunk size
    summary = (
        df.groupby("chunk_size")
        .agg(
            {
                "num_chunks_total": "first",
                "avg_retrieval_score": "mean",
                "avg_context_relevance": "mean",
                "max_context_relevance": "mean",
            }
        )
        .round(4)
    )

    # Save summary table
    summary.to_csv(output_dir / "chunk_size_comparison.csv")

    # Generate comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    chunk_sizes = summary.index.tolist()

    # Chart 1: Number of chunks
    axes[0].bar(
        [str(s) for s in chunk_sizes],
        summary["num_chunks_total"],
        color=["#667eea", "#764ba2", "#f093fb"],
    )
    axes[0].set_title("Total Chunks by Size", fontweight="bold")
    axes[0].set_xlabel("Chunk Size")
    axes[0].set_ylabel("Number of Chunks")

    # Chart 2: Average retrieval score
    axes[1].bar(
        [str(s) for s in chunk_sizes],
        summary["avg_retrieval_score"],
        color=["#667eea", "#764ba2", "#f093fb"],
    )
    axes[1].set_title("Avg Retrieval Score", fontweight="bold")
    axes[1].set_xlabel("Chunk Size")
    axes[1].set_ylabel("Score")

    # Chart 3: Context relevance
    axes[2].bar(
        [str(s) for s in chunk_sizes],
        summary["avg_context_relevance"],
        color=["#667eea", "#764ba2", "#f093fb"],
    )
    axes[2].set_title("Avg Context Relevance", fontweight="bold")
    axes[2].set_xlabel("Chunk Size")
    axes[2].set_ylabel("Relevance Score")

    plt.tight_layout()
    plt.savefig(
        output_dir / "chunk_size_comparison.png", dpi=150, bbox_inches="tight"
    )
    plt.close()

    logger.info("Comparison report saved to %s", output_dir)
    return summary


if __name__ == "__main__":
    # Example usage
    print("Run this module with actual documents to compare chunk sizes.")
    print("Example:")
    print("  from evaluation.chunk_size_comparison import compare_chunk_sizes")
    print("  df = compare_chunk_sizes(documents, test_queries)")
