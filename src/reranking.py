
from typing import Any

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    Rerank retrieved document chunks using a cross-encoder model.

    Unlike bi-encoder retrieval, a cross-encoder evaluates the
    query and each document together to produce a relevance score.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Rerank retrieved documents according to query relevance.

        Each document must contain:
        - text
        - source
        - page

        Returns the highest-scoring documents first.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not documents:
            return []

        for document in documents:
            if not isinstance(document, dict):
                raise ValueError("Each document must be a dictionary.")

            if not isinstance(document.get("text"), str):
                raise ValueError("Each document must contain text.")

        pairs = [
            (query, document["text"])
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        ranked_documents = []

        for document, score in zip(documents, scores):
            result = document.copy()
            result["rerank_score"] = float(score)
            result["retrieval_method"] = "Cross-Encoder Reranking"
            ranked_documents.append(result)

        ranked_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return ranked_documents[:top_k]
