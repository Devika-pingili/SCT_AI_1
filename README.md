
# Production Hybrid RAG Pipeline with Source Citations

A production-oriented Retrieval-Augmented Generation (RAG) system that processes PDF documents, retrieves relevant information using hybrid search, reranks retrieved passages, and generates grounded answers with document and page-level source citations.

Developed as part of the SkillCraft Technology AI Engineering Internship.

## Features

- PDF ingestion and page-aware text extraction.
- Configurable overlapping text chunking.
- BM25 keyword-based retrieval.
- Dense semantic retrieval using Sentence Transformers.
- Persistent vector storage with ChromaDB.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-Encoder passage reranking.
- Grounded answer generation using Google Gemini.
- Source citations containing document names and page numbers.
- Interactive Streamlit interface.
- Automated unit and integration-oriented tests.
- Retrieval evaluation using Precision@K, Recall@K, MRR, and latency.

## Architecture

```text
                  PDF Documents
                        |
                        v
                Document Ingestion
                        |
                        v
              Text Extraction and Chunking
                        |
               +--------+--------+
               |                 |
               v                 v
          BM25 Search        Dense Search
               |                 |
               +--------+--------+
                        |
                        v
                 Hybrid Retrieval
                  (RRF Fusion)
                        |
                        v
                Cross-Encoder
                   Reranking
                        |
                        v
                Context Construction
                        |
                        v
                   Gemini LLM
                        |
                        v
               Grounded Answer
                + Citations
                        |
                        v
                Streamlit Interface
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| PDF Processing | PyPDF |
| Keyword Retrieval | BM25 |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Hybrid Fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM | Google Gemini |
| Interface | Streamlit |
| Testing | Pytest |

## Project Structure

```text
SCT_AI_1/
├── app/
│   └── main.py
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── dense_retrieval.py
│   ├── hybrid_retrieval.py
│   ├── reranking.py
│   └── generation.py
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_dense_retrieval.py
│   ├── test_hybrid_retrieval.py
│   ├── test_reranking.py
│   ├── test_generation.py
│   └── test_evaluation.py
├── evaluation/
│   └── evaluate_retrieval.py
├── data/
│   └── sample_documents/
├── screenshots/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd SCT_AI_1
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never commit actual API keys or the `.env` file.

## Running the Application

From the project root:

```bash
PYTHONPATH=. streamlit run app/main.py
```

Open the local Streamlit URL displayed in the terminal.

Upload PDF documents and ask questions about their contents.

## Running Tests

Execute the automated test suite:

```bash
python -m pytest -v
```

Latest test result:

**40 passed**

## Retrieval Evaluation

Run the benchmark:

```bash
python -m evaluation.evaluate_retrieval
```

The evaluation compares:

- BM25 keyword retrieval.
- Dense semantic retrieval.
- Hybrid retrieval using RRF.
- Hybrid retrieval followed by Cross-Encoder reranking.

### Evaluation Metrics

- Precision@K: Proportion of retrieved results that are relevant.
- Recall@K: Proportion of relevant results retrieved.
- Mean Reciprocal Rank (MRR): Measures how highly the first relevant result is ranked.
- Average latency: Average retrieval or retrieval-plus-reranking execution time.

### Sample Benchmark Results

The following results were measured using five manually labelled queries over five chunks from the included fictional Community Food Support sample document.

| Method | Precision@3 | Recall@3 | MRR | Average Latency |
|---|---:|---:|---:|---:|
| BM25 | 0.4000 | 0.9000 | 0.7000 | 0.32 ms |
| Dense | 0.4667 | 1.0000 | 0.8000 | 33.77 ms |
| Hybrid RRF | 0.4667 | 1.0000 | 0.8000 | 25.36 ms |
| Cross-Encoder | 0.4667 | 1.0000 | 0.9000 | 282.30 ms |

**Observations:**

- Dense and hybrid retrieval achieved full Recall@3 on this benchmark.
- Cross-Encoder reranking achieved the highest MRR.
- BM25 had the lowest measured latency.
- Cross-Encoder reranking introduced additional computational overhead.

These are small-corpus experimental results, not production-scale performance guarantees. Latency depends on hardware, model loading, and system conditions.

## Security

- API keys are loaded from environment variables.
- `.env` files are excluded from version control.
- Generated vector database files are excluded from version control.
- Sample documents should only be committed when their distribution is permitted.

## Future Improvements

- Expand the manually labelled evaluation dataset.
- Evaluate retrieval on larger document collections.
- Add configurable retrieval and reranking parameters.
- Improve monitoring and error handling.
- Explore cloud deployment and scalable vector storage.

## Author

Developed as part of the SkillCraft Technology AI Engineering Internship.
