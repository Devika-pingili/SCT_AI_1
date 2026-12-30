
import pytest

from src.retrieval import BM25Retriever, tokenize


def sample_chunks():
    return [
        {
            "text": "Machine learning is used in healthcare for disease prediction.",
            "source": "ml.pdf",
            "page": 1,
        },
        {
            "text": "Python is a popular programming language for web development.",
            "source": "python.pdf",
            "page": 2,
        },
        {
            "text": "Deep learning uses neural networks for image recognition.",
            "source": "dl.pdf",
            "page": 3,
        },
    ]


def test_tokenize():
    assert tokenize("Machine Learning!") == ["machine", "learning"]


def test_bm25_returns_relevant_results():
    retriever = BM25Retriever(sample_chunks())

    results = retriever.search("machine learning healthcare", top_k=2)

    assert len(results) == 2
    assert results[0]["source"] == "ml.pdf"
    assert results[0]["page"] == 1
    assert results[0]["retrieval_method"] == "BM25"


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_bm25_rejects_empty_query():
    retriever = BM25Retriever(sample_chunks())

    with pytest.raises(ValueError):
        retriever.search("   ")


def test_bm25_rejects_invalid_top_k():
    retriever = BM25Retriever(sample_chunks())

    with pytest.raises(ValueError):
        retriever.search("machine learning", top_k=0)
