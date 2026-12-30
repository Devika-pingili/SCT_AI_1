
from src.ingestion import chunk_pages


def test_chunk_pages_preserves_metadata():
    pages = [
        {
            "text": "A" * 2500,
            "source": "sample.pdf",
            "page": 3,
        }
    ]

    chunks = chunk_pages(pages, chunk_size=1000, overlap=200)

    assert len(chunks) == 3
    assert chunks[0]["source"] == "sample.pdf"
    assert chunks[0]["page"] == 3
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 1000


def test_chunk_pages_rejects_invalid_overlap():
    pages = [{"text": "Sample text", "source": "sample.pdf", "page": 1}]

    try:
        chunk_pages(pages, chunk_size=100, overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        pass
