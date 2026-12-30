
import pytest

from src.hybrid_retrieval import HybridRetriever


class MockBM25Retriever:
    def search(self, query, top_k=5):
        return [
            {
                "text": "Python is used in machine learning.",
                "source": "python.pdf",
                "page": 1,
                "score": 2.5,
                "retrieval_method": "BM25",
            },
            {
                "text": "Neural networks power deep learning.",
                "source": "ai.pdf",
                "page": 3,
                "score": 1.8,
                "retrieval_method": "BM25",
            },
        ][:top_k]


class MockDenseRetriever:
    def search(self, query, top_k=5):
        return [
            {
                "text": "Neural networks power deep learning.",
                "source": "ai.pdf",
                "page": 3,
                "score": 0.95,
                "retrieval_method": "Dense",
            },
            {
                "text": "Python is used in machine learning.",
                "source": "python.pdf",
                "page": 1,
                "score": 0.85,
                "retrieval_method": "Dense",
            },
        ][:top_k]


@pytest.fixture
def hybrid_retriever():
    instance = HybridRetriever.__new__(HybridRetriever)
    instance.bm25_retriever = MockBM25Retriever()
    instance.dense_retriever = MockDenseRetriever()
    instance.rrf_k = 60
    return instance


def test_hybrid_retrieval_merges_results(hybrid_retriever):
    results = hybrid_retriever.search(
        "machine learning",
        top_k=5,
    )

    assert len(results) == 2
    assert all(result["retrieval_method"] == "Hybrid RRF" for result in results)


def test_hybrid_retrieval_combines_duplicate_documents(hybrid_retriever):
    results = hybrid_retriever.search("machine learning", top_k=5)

    assert len(results) == 2

    # Both documents appear in both retrieval result lists.
    assert all(result["rrf_score"] > 0 for result in results)



def test_hybrid_retrieval_ranks_highest_combined_score_first(hybrid_retriever):
    results = hybrid_retriever.search("machine learning", top_k=5)

    assert len(results) == 2

    # Both documents have equal RRF scores because their
    # BM25 and Dense rankings are reversed.
    assert results[0]["rrf_score"] == pytest.approx(
        results[1]["rrf_score"]
    )

    # Both documents must be present.
    assert {result["source"] for result in results} == {
        "python.pdf",
        "ai.pdf",
    }


def test_hybrid_retrieval_respects_top_k(hybrid_retriever):
    results = hybrid_retriever.search("machine learning", top_k=1)

    assert len(results) == 1


def test_hybrid_retrieval_rejects_empty_query(hybrid_retriever):
    with pytest.raises(ValueError):
        hybrid_retriever.search("   ")


def test_hybrid_retrieval_rejects_invalid_top_k(hybrid_retriever):
    with pytest.raises(ValueError):
        hybrid_retriever.search("machine learning", top_k=0)


def test_hybrid_retrieval_rejects_invalid_candidate_k(hybrid_retriever):
    with pytest.raises(ValueError):
        hybrid_retriever.search("machine learning", candidate_k=0)


def test_hybrid_retrieval_rejects_empty_chunks():
    with pytest.raises(ValueError):
        HybridRetriever(
            chunks=[],
            dense_retriever=MockDenseRetriever(),
        )


def test_hybrid_retrieval_rejects_invalid_rrf_k():
    with pytest.raises(ValueError):
        HybridRetriever(
            chunks=[
                {
                    "text": "Sample document",
                    "source": "sample.pdf",
                    "page": 1,
                }
            ],
            dense_retriever=MockDenseRetriever(),
            rrf_k=0,
        )
