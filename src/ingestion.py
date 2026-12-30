
from pathlib import Path
from typing import Any

from pypdf import PdfReader


def extract_pdf_pages(pdf_path: str | Path) -> list[dict[str, Any]]:
    """
    Extract text from a PDF while preserving page numbers.

    Returns one dictionary per page containing:
    - text
    - source filename
    - page number (1-indexed)
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text.strip(),
                "source": pdf_path.name,
                "page": page_number,
            })

    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    """
    Split extracted page text into overlapping chunks.

    Each chunk retains its original document and page metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []

    for page_data in pages:
        text = page_data["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": page_data["source"],
                    "page": page_data["page"],
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks


def load_and_chunk_pdfs(
    directory: str | Path,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    """Load all PDFs in a directory and return their text chunks."""
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(f"No PDF documents found in {directory}")

    all_chunks = []

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path)
        all_chunks.extend(
            chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
        )

    if not all_chunks:
        raise ValueError("No extractable text found in the PDF documents.")

    return all_chunks
