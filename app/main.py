
import os
import tempfile
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from src.ingestion import load_and_chunk_pdfs
from src.dense_retrieval import DenseRetriever
from src.hybrid_retrieval import HybridRetriever
from src.reranking import CrossEncoderReranker
from src.generation import AnswerGenerator


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="Production Hybrid RAG Assistant",
    page_icon="📚",
    layout="wide",
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("TOP_K", "5"))

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

CHROMA_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    "data/chroma_db",
)

# Each processing session receives its own collection.
COLLECTION_PREFIX = "rag_"


# --------------------------------------------------
# STREAMLIT SESSION STATE
# --------------------------------------------------

def initialize_session():
    """Initialize application session variables."""

    defaults = {
        "documents_processed": False,
        "chunks": [],
        "dense_retriever": None,
        "hybrid_retriever": None,
        "collection_name": None,
        "document_count": 0,
        "chunk_count": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session()


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_reranker():
    """Load the cross-encoder once and reuse it."""

    return CrossEncoderReranker(
        model_name=RERANKER_MODEL,
    )


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

def process_uploaded_pdfs(uploaded_files):
    """
    Extract PDF text and create overlapping chunks.
    Uploaded files are temporarily stored on disk.
    """

    if not uploaded_files:
        raise ValueError("Please upload at least one PDF.")

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)

        for index, uploaded_file in enumerate(uploaded_files):

            safe_name = Path(uploaded_file.name).name

            file_path = temp_path / f"{index}_{safe_name}"

            file_path.write_bytes(
                uploaded_file.getvalue()
            )

        chunks = load_and_chunk_pdfs(
            temp_path,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )

    return chunks


def clear_previous_index():
    """
    Delete the previous ChromaDB collection when replacing
    the currently indexed documents.
    """

    previous_retriever = st.session_state.dense_retriever
    previous_collection = st.session_state.collection_name

    if previous_retriever and previous_collection:
        try:
            previous_retriever.client.delete_collection(
                name=previous_collection
            )
        except Exception:
            pass


def build_document_index(uploaded_files):
    """
    Build BM25 and dense indexes once after document upload.
    """

    chunks = process_uploaded_pdfs(uploaded_files)

    # Use a unique collection to isolate this processing session.
    collection_name = f"{COLLECTION_PREFIX}{uuid4().hex}"

    dense_retriever = DenseRetriever(
        persist_directory=CHROMA_DB_PATH,
        model_name=EMBEDDING_MODEL,
        collection_name=collection_name,
    )

    dense_retriever.add_documents(chunks)

    # Build the hybrid retriever once.
    hybrid_retriever = HybridRetriever(
        chunks=chunks,
        dense_retriever=dense_retriever,
    )

    # Replace the old collection only after the new index
    # has been successfully constructed.
    clear_previous_index()

    st.session_state.chunks = chunks
    st.session_state.dense_retriever = dense_retriever
    st.session_state.hybrid_retriever = hybrid_retriever
    st.session_state.collection_name = collection_name

    st.session_state.documents_processed = True
    st.session_state.document_count = len(uploaded_files)
    st.session_state.chunk_count = len(chunks)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📚 Production Hybrid RAG Assistant")

st.markdown(
    """
    Ask questions about your PDF documents using
    **Hybrid Retrieval, Cross-Encoder Reranking and Google Gemini**.

    Answers are grounded in retrieved document passages
    and accompanied by source citations.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR: DOCUMENT MANAGEMENT
# --------------------------------------------------

with st.sidebar:

    st.header("📂 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button(
        "Process Documents",
        type="primary",
        use_container_width=True,
    ):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:
            try:
                with st.spinner(
                    "Extracting documents and building indexes..."
                ):
                    build_document_index(uploaded_files)

                st.success("Documents indexed successfully!")

            except Exception as error:
                st.error(
                    f"Document processing failed: {error}"
                )

    st.divider()

    st.subheader("Index Statistics")

    if st.session_state.documents_processed:

        st.metric(
            "Uploaded PDFs",
            st.session_state.document_count,
        )

        st.metric(
            "Indexed chunks",
            st.session_state.chunk_count,
        )

        st.success("Index ready")

    else:
        st.info("No documents indexed yet.")

    if st.button(
        "Clear Document Index",
        use_container_width=True,
    ):

        clear_previous_index()

        st.session_state.documents_processed = False
        st.session_state.chunks = []
        st.session_state.dense_retriever = None
        st.session_state.hybrid_retriever = None
        st.session_state.collection_name = None
        st.session_state.document_count = 0
        st.session_state.chunk_count = 0

        st.success("Document index cleared.")


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

st.header("💬 Ask Your Documents")

query = st.text_input(
    "Enter your question",
    placeholder="Example: What are the main findings in the document?",
)

if st.button(
    "Generate Answer",
    type="primary",
    use_container_width=True,
):

    if not query.strip():

        st.warning("Please enter a question.")

    elif not st.session_state.documents_processed:

        st.warning(
            "Please upload and process PDF documents first."
        )

    else:

        try:

            with st.spinner(
                "Retrieving relevant passages and generating your answer..."
            ):

                # Reuse the existing hybrid index.
                hybrid_retriever = (
                    st.session_state.hybrid_retriever
                )

                candidates = hybrid_retriever.search(
                    query,
                    top_k=TOP_K,
                    candidate_k=max(TOP_K * 2, 10),
                )

                # Rerank the retrieved passages.
                reranker = load_reranker()

                reranked_results = reranker.rerank(
                    query,
                    candidates,
                    top_k=TOP_K,
                )

                # Generate a grounded answer.
                generator = AnswerGenerator()

                answer_result = generator.generate_answer(
                    query,
                    reranked_results,
                )

            # ------------------------------------------
            # GENERATED ANSWER
            # ------------------------------------------

            st.subheader("📝 Generated Answer")

            st.markdown(answer_result["answer"])

            # ------------------------------------------
            # SOURCE CITATIONS
            # ------------------------------------------

            st.subheader("📑 Source Citations")

            if answer_result["citations"]:

                for citation in answer_result["citations"]:
                    source_numbers = ", ".join(
                        str(number)
                        for number in citation["source_ids"]
                    )

                    st.markdown(
                        f"- **[Source {source_numbers}]** "
                        f"{citation['source']} "
                        f"— Page {citation['page']}"
                    )

            else:

                st.info("No source citations available.")

            # ------------------------------------------
            # RETRIEVAL TRANSPARENCY
            # ------------------------------------------

            with st.expander(
                "View Retrieved Passages and Relevance Scores"
            ):

                for index, result in enumerate(
                    reranked_results,
                    start=1,
                ):

                    st.markdown(
                        f"### Passage {index}"
                    )

                    st.write(result["text"])

                    st.caption(
                        f"Source: {result['source']} | "
                        f"Page: {result['page']} | "
                        f"Rerank Score: "
                        f"{result['rerank_score']:.4f}"
                    )

                    st.divider()

        except Exception as error:

            st.error(
                f"Unable to generate answer: {error}"
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Powered by Python | Streamlit | BM25 | "
    "Sentence Transformers | ChromaDB | "
    "Cross-Encoder | Google Gemini"
)
