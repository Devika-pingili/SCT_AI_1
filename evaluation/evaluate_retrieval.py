
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

from src.ingestion import load_and_chunk_pdfs
from src.retrieval import BM25Retriever
from src.dense_retrieval import DenseRetriever
from src.hybrid_retrieval import HybridRetriever
from src.reranking import CrossEncoderReranker


# ============================================================
# EVALUATION METRICS
# ============================================================

def precision_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    """Calculate the proportion of top-k results that are relevant."""

    if k <= 0:
        raise ValueError("k must be positive.")

    if not retrieved:
        return 0.0

    top_results = retrieved[:k]
    relevant_count = sum(item in relevant for item in top_results)

    return relevant_count / k


def recall_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    """Calculate the proportion of relevant items found in top-k."""

    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant:
        return 0.0

    top_results = retrieved[:k]
    relevant_count = sum(item in relevant for item in top_results)

    return relevant_count / len(relevant)


def mean_reciprocal_rank(
    retrieved: list[str],
    relevant: set[str],
) -> float:
    """Calculate reciprocal rank of the first relevant result."""

    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank

    return 0.0


def evaluate_retrieval(
    evaluation_data: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, float]:
    """Calculate average retrieval metrics across queries."""

    if k <= 0:
        raise ValueError("k must be positive.")

    if not evaluation_data:
        raise ValueError("Evaluation dataset cannot be empty.")

    precision_scores = []
    recall_scores = []
    reciprocal_ranks = []

    for item in evaluation_data:
        retrieved = item["retrieved"]
        relevant = set(item["relevant"])

        precision_scores.append(
            precision_at_k(retrieved, relevant, k)
        )
        recall_scores.append(
            recall_at_k(retrieved, relevant, k)
        )
        reciprocal_ranks.append(
            mean_reciprocal_rank(retrieved, relevant)
        )

    total = len(evaluation_data)

    return {
        f"Precision@{k}": sum(precision_scores) / total,
        f"Recall@{k}": sum(recall_scores) / total,
        "MRR": sum(reciprocal_ranks) / total,
    }


# ============================================================
# MANUALLY JUDGED BENCHMARK
# ============================================================

BENCHMARK = [
    {
        "query": "What are the donation timings for each collection point?",
        "relevant": {"chunk_1", "chunk_2"},
    },
    {
        "query": "Which food items are accepted and which are prohibited?",
        "relevant": {"chunk_1", "chunk_2"},
    },
    {
        "query": "What tasks must volunteers perform when handling donations?",
        "relevant": {"chunk_2"},
    },
    {
        "query": "How frequently can a household submit a request and how are requests prioritized?",
        "relevant": {"chunk_3"},
    },
    {
        "query": "What food safety checks must volunteers perform?",
        "relevant": {"chunk_3"},
    },
]


# ============================================================
# DOCUMENT IDENTIFICATION
# ============================================================

def get_chunk_id(
    result: dict[str, Any],
    chunk_lookup: dict[tuple, str],
) -> str:
    """Map a retrieved result back to its original chunk ID."""

    key = (
        result["source"],
        result["page"],
        result["text"],
    )

    if key not in chunk_lookup:
        raise ValueError(
            f"Retrieved chunk could not be identified: {key[0]}"
        )

    return chunk_lookup[key]


# ============================================================
# REAL PIPELINE EVALUATION
# ============================================================

def main():

    print("\n========== LOADING SAMPLE DOCUMENTS ==========\n")

    document_directory = Path("data/sample_documents")

    chunks = load_and_chunk_pdfs(document_directory)

    print(f"Documents directory: {document_directory}")
    print(f"Total chunks loaded: {len(chunks)}")

    if len(chunks) < 3:
        raise ValueError(
            "At least three chunks are required for this benchmark."
        )

    # Assign stable IDs based on the current chunk order.
    chunk_lookup = {}

    for index, chunk in enumerate(chunks, start=1):
        chunk_lookup[
            (chunk["source"], chunk["page"], chunk["text"])
        ] = f"chunk_{index}"

    print("\n========== BUILDING RETRIEVERS ==========\n")

    bm25 = BM25Retriever(chunks)

    # Temporary ChromaDB prevents mixing evaluation data
    # with the application's persistent database.
    with TemporaryDirectory(prefix="rag_evaluation_") as temp_dir:

        dense = DenseRetriever(
            persist_directory=temp_dir,
            collection_name=f"rag_eval_{uuid4().hex}",
        )

        dense.add_documents(chunks)

        hybrid = HybridRetriever(
            chunks=chunks,
            dense_retriever=dense,
        )

        reranker = CrossEncoderReranker()

        print("BM25 retriever ready.")
        print("Dense retriever ready.")
        print("Hybrid retriever ready.")
        print("Cross-Encoder reranker ready.")

        retrievers = {
            "BM25": lambda query: bm25.search(
                query,
                top_k=3,
            ),
            "Dense": lambda query: dense.search(
                query,
                top_k=3,
            ),
            "Hybrid RRF": lambda query: hybrid.search(
                query,
                top_k=5,
                candidate_k=5,
            ),
        }

        evaluation_results = {
            name: [] for name in retrievers
        }

        evaluation_results["Cross-Encoder"] = []

        latency_results = {
            name: [] for name in evaluation_results
        }

        print("\n========== RUNNING BENCHMARK ==========\n")

        for number, benchmark_item in enumerate(
            BENCHMARK,
            start=1,
        ):

            query = benchmark_item["query"]
            relevant = benchmark_item["relevant"]

            print(f"\nQuery {number}: {query}")

            hybrid_documents = None

            for name, retrieve in retrievers.items():

                start_time = perf_counter()

                documents = retrieve(query)

                elapsed = (perf_counter() - start_time) * 1000

                retrieved_ids = [
                    get_chunk_id(document, chunk_lookup)
                    for document in documents[:3]
                ]

                evaluation_results[name].append({
                    "retrieved": retrieved_ids,
                    "relevant": relevant,
                })

                latency_results[name].append(elapsed)

                if name == "Hybrid RRF":
                    hybrid_documents = documents

                print(
                    f"  {name}: {retrieved_ids} "
                    f"({elapsed:.2f} ms)"
                )

            # Rerank the hybrid candidates.
            start_time = perf_counter()

            reranked_documents = reranker.rerank(
                query,
                hybrid_documents,
                top_k=3,
            )

            elapsed = (perf_counter() - start_time) * 1000

            reranked_ids = [
                get_chunk_id(document, chunk_lookup)
                for document in reranked_documents[:3]
            ]

            evaluation_results["Cross-Encoder"].append({
                "retrieved": reranked_ids,
                "relevant": relevant,
            })

            # Include hybrid retrieval + reranking for fair pipeline timing.
            total_elapsed = latency_results["Hybrid RRF"][-1] + elapsed

            latency_results["Cross-Encoder"].append(total_elapsed)

            print(
                f"  Cross-Encoder: {reranked_ids} "
                f"({total_elapsed:.2f} ms)"
            )

        # ====================================================
        # FINAL METRICS
        # ====================================================

        print("\n\n========== FINAL EVALUATION RESULTS ==========\n")

        print(
            f"{'Method':<18}"
            f"{'Precision@3':<16}"
            f"{'Recall@3':<14}"
            f"{'MRR':<12}"
            f"{'Avg Latency (ms)':<18}"
        )

        print("-" * 78)

        for name, data in evaluation_results.items():

            metrics = evaluate_retrieval(data, k=3)

            average_latency = (
                sum(latency_results[name])
                / len(latency_results[name])
            )

            print(
                f"{name:<18}"
                f"{metrics['Precision@3']:<16.4f}"
                f"{metrics['Recall@3']:<14.4f}"
                f"{metrics['MRR']:<12.4f}"
                f"{average_latency:<18.2f}"
            )

        print("\n==============================================")
        print("Evaluation completed successfully.")
        print(f"Benchmark queries: {len(BENCHMARK)}")
        print(f"Documents: {len(chunks)}")
        print("==============================================\n")


if __name__ == "__main__":
    main()
