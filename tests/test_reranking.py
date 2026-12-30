
import pytest

from src.reranking import CrossEncoderReranker


class MockCrossEncoder:
    """Mock model to test reranking without downloading the real model."""

    def predict(self, pairs, show_progress_bar=False):
        return [0.2, 0.9, 0.5]


def sample_documents():
    return [
        {
            "text": "Python is used for web development.",
            "source": "python.pdf",
            "page": 1,
        },
        {
            "text": "Machine learning helps predict diseases.",
            "source": "ml.pdf",
            "page": 2,
        },
        {
            "text": "Deep learning uses neural networks.",
            "source": "dl.pdf",
            "page": 3,
        },
    ]


@pytest.fixture
def reranker():
    instance = CrossEncoderReranker.__new__(CrossEncoderReranker)
    instance.model = MockCrossEncoder()
    return instance


def test_reranking_sorts_by_relevance(reranker):
    results = reranker.rerank(
        "Explain machine learning",
        sample_documents(),
        top_k=3,
    )

    assert len(results) == 3
    assert results[0]["source"] == "ml.pdf"
    assert results[0]["rerank_score"] == pytest.approx(0.9)
    assert results[0]["retrieval_method"] == "Cross-Encoder Reranking"


def test_reranking_returns_top_k(reranker):
    results = reranker.rerank(
        "Explain machine learning",
        sample_documents(),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["rerank_score"] >= results[1]["rerank_score"]


def test_reranking_rejects_empty_query(reranker):
    with pytest.raises(ValueError):
        reranker.rerank("   ", sample_documents())


def test_reranking_rejects_invalid_top_k(reranker):
    with pytest.raises(ValueError):
        reranker.rerank("machine learning", sample_documents(), top_k=0)


def test_reranking_handles_empty_documents(reranker):
    results = reranker.rerank("machine learning", [], top_k=5)

    assert results == []


def test_reranking_rejects_invalid_document(reranker):
    documents = [{"source": "invalid.pdf", "page": 1}]

    with pytest.raises(ValueError):
        reranker.rerank("machine learning", documents)
