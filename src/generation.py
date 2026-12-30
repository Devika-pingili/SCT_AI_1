
import os
from typing import Any

from dotenv import load_dotenv
from google import genai


class AnswerGenerator:
    """
    Generate context-grounded answers using Google Gemini.

    Each source reference maps to its original document and page.
    """

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
    ):
        load_dotenv()

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. "
                "Add your Gemini API key to the .env file."
            )

        self.model_name = model_name
        self.client = genai.Client(api_key=self.api_key)

    def generate_answer(
        self,
        query: str,
        retrieved_documents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate an answer with traceable source citations."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not retrieved_documents:
            return {
                "answer": (
                    "I could not find relevant information "
                    "in the provided documents to answer this question."
                ),
                "citations": [],
            }

        context_parts = []
        citations = []
        citation_lookup = {}

        for document in retrieved_documents:

            text = document.get("text", "")
            source = document.get("source", "Unknown source")
            page = document.get("page", "Unknown")

            if not isinstance(text, str) or not text.strip():
                continue

            # Source numbers match the context supplied to Gemini.
            source_id = len(context_parts) + 1

            context_parts.append(
                f"[Source {source_id}]\n"
                f"Document: {source}\n"
                f"Page: {page}\n"
                f"Content: {text}"
            )

            citation_key = (source, page)

            if citation_key not in citation_lookup:
                citation = {
                    "source_ids": [source_id],
                    "source": source,
                    "page": page,
                }

                citation_lookup[citation_key] = citation
                citations.append(citation)

            else:
                citation_lookup[citation_key]["source_ids"].append(
                    source_id
                )

        if not context_parts:
            return {
                "answer": (
                    "I could not find usable text in the retrieved documents."
                ),
                "citations": [],
            }

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a reliable document question-answering assistant.

Answer the user's question using ONLY the supplied document context.

Instructions:
1. Do not introduce facts that are not supported by the context.
2. If the context does not contain enough information, clearly say so.
3. Cite supporting passages using their exact [Source N] identifiers.
4. Preserve important technical details and numerical values.
5. Provide a clear and concise answer.
6. Never invent document names, page numbers, or source identifiers.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{query}

ANSWER:
"""

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )

        answer = (response.text or "").strip()

        if not answer:
            answer = (
                "The language model did not return a usable answer. "
                "Please try again."
            )

        return {
            "answer": answer,
            "citations": citations,
        }
