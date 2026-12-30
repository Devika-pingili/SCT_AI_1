
from typing import Any

from src.retrieval import BM25Retriever
from src.dense_retrieval import DenseRetriever


class HybridRetriever:
    """
    Combine BM25 keyword retrieval and dense semantic retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        dense_retriever: DenseRetriever,
        rrf_k: int = 60,
    ):
        if not chunks:
            raise ValueError("Cannot build hybrid index from empty chunks.")

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.bm25_retriever = BM25Retriever(chunks)
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Retrieve candidates from both retrievers and merge them
        using Reciprocal Rank Fusion.

        RRF score:
            score = sum(1 / (rrf_k + rank))

        Documents appearing in both result lists receive
        contributions from both retrieval methods.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")

        bm25_results = self.bm25_retriever.search(
            query,
            top_k=candidate_k,
        )

        dense_results = self.dense_retriever.search(
            query,
            top_k=candidate_k,
        )

        fused_results = {}

        # Add BM25 ranking contributions.
        for rank, document in enumerate(bm25_results, start=1):
            key = (document["source"], document["page"], document["text"])

            if key not in fused_results:
                fused_results[key] = {
                    "text": document["text"],
                    "source": document["source"],
                    "page": document["page"],
                    "rrf_score": 0.0,
                    "retrieval_methods": [],
                }

            fused_results[key]["rrf_score"] += (
                1.0 / (self.rrf_k + rank)
            )

            fused_results[key]["retrieval_methods"].append("BM25")

        # Add dense retrieval ranking contributions.
        for rank, document in enumerate(dense_results, start=1):
            key = (document["source"], document["page"], document["text"])

            if key not in fused_results:
                fused_results[key] = {
                    "text": document["text"],
                    "source": document["source"],
                    "page": document["page"],
                    "rrf_score": 0.0,
                    "retrieval_methods": [],
                }

            fused_results[key]["rrf_score"] += (
                1.0 / (self.rrf_k + rank)
            )

            fused_results[key]["retrieval_methods"].append("Dense")

        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        for result in ranked_results:
            result["retrieval_method"] = "Hybrid RRF"

        return ranked_results[:top_k]
