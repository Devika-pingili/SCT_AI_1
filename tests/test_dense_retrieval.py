
from src.dense_retrieval import DenseRetriever


def test_dense_retrieval_add_and_search(tmp_path):
    retriever = DenseRetriever(
        persist_directory=str(tmp_path / "chroma_test"),
        collection_name="test_documents",
    )

    chunks = [
        {
            "text": "Machine learning helps doctors detect diseases.",
            "source": "healthcare.pdf",
            "page": 2,
        },
        {
            "text": "Python is used to build web applications.",
            "source": "programming.pdf",
            "page": 4,
        },
    ]

    count = retriever.add_documents(chunks)

    assert count == 2

    results = retriever.search(
        "How can artificial intelligence help medical professionals?",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["source"] == "healthcare.pdf"
    assert results[0]["page"] == 2
    assert results[0]["retrieval_method"] == "Dense"
    assert results[0]["score"] <= 1.0


def test_dense_retrieval_rejects_empty_documents(tmp_path):
    retriever = DenseRetriever(
        persist_directory=str(tmp_path / "chroma_empty"),
        collection_name="empty_documents",
    )

    try:
        retriever.add_documents([])
        assert False, "Expected ValueError"
    except ValueError:
        pass
