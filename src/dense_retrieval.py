
from pathlib import Path
from typing import Any
import uuid

import chromadb
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    """Semantic document retrieval using Sentence Transformers and ChromaDB."""

    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        collection_name: str = "rag_documents",
    ):
        self.persist_directory = str(Path(persist_directory))
        self.model = SentenceTransformer(model_name, device="cpu")

        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, chunks: list[dict[str, Any]]) -> int:
        """Generate embeddings and store document chunks."""
        if not chunks:
            raise ValueError("Cannot add an empty document list.")

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        ids = [str(uuid.uuid4()) for _ in chunks]

        metadatas = [
            {
                "source": str(chunk["source"]),
                "page": int(chunk["page"]),
            }
            for chunk in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve semantically similar document chunks."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.collection.count() == 0:
            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []

        for document, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            retrieved.append({
                "text": document,
                "source": metadata["source"],
                "page": metadata["page"],
                "score": float(1 - distance),
                "retrieval_method": "Dense",
            })

        return retrieved
