
import pytest

from src.generation import AnswerGenerator


class MockResponse:
    def __init__(self, text):
        self.text = text


class MockModels:
    def __init__(self, response_text="Machine learning is used in healthcare. [Source 1]"):
        self.response_text = response_text
        self.received_prompt = None
        self.received_model = None

    def generate_content(self, model, contents):
        self.received_model = model
        self.received_prompt = contents
        return MockResponse(self.response_text)


class MockClient:
    def __init__(self, response_text="Machine learning is used in healthcare. [Source 1]"):
        self.models = MockModels(response_text)


@pytest.fixture
def generator():
    instance = AnswerGenerator.__new__(AnswerGenerator)
    instance.model_name = "gemini-test-model"
    instance.client = MockClient()
    return instance


def sample_documents():
    return [
        {
            "text": "Machine learning helps doctors predict diseases.",
            "source": "healthcare.pdf",
            "page": 2,
        },
        {
            "text": "Neural networks are used in image recognition.",
            "source": "ai.pdf",
            "page": 5,
        },
    ]


def test_generate_answer_returns_answer_and_citations(generator):
    result = generator.generate_answer(
        "How is machine learning used?",
        sample_documents(),
    )

    assert "answer" in result
    assert "citations" in result
    assert "healthcare" in result["answer"]
    assert len(result["citations"]) == 2


def test_generate_answer_includes_source_context(generator):
    generator.generate_answer(
        "Explain machine learning",
        sample_documents(),
    )

    prompt = generator.client.models.received_prompt

    assert "healthcare.pdf" in prompt
    assert "ai.pdf" in prompt
    assert "Page: 2" in prompt
    assert "Page: 5" in prompt


def test_generate_answer_rejects_empty_query(generator):
    with pytest.raises(ValueError):
        generator.generate_answer("   ", sample_documents())


def test_generate_answer_handles_empty_documents(generator):
    result = generator.generate_answer("What is AI?", [])

    assert result["citations"] == []
    assert "could not find" in result["answer"].lower()


def test_generate_answer_handles_empty_document_text(generator):
    documents = [
        {
            "text": "   ",
            "source": "empty.pdf",
            "page": 1,
        }
    ]

    result = generator.generate_answer("What is AI?", documents)

    assert result["citations"] == []
    assert "could not find" in result["answer"].lower()


def test_generate_answer_handles_empty_model_response(generator):
    generator.client = MockClient(response_text="")

    result = generator.generate_answer(
        "Explain machine learning",
        sample_documents(),
    )

    assert result["answer"] != ""
    assert len(result["citations"]) == 2


def test_generate_answer_deduplicates_citations(generator):
    documents = [
        {
            "text": "Machine learning is useful.",
            "source": "ml.pdf",
            "page": 1,
        },
        {
            "text": "Machine learning has applications.",
            "source": "ml.pdf",
            "page": 1,
        },
    ]

    result = generator.generate_answer("Explain ML", documents)

    assert len(result["citations"]) == 1


def test_generate_answer_uses_configured_model(generator):
    generator.generate_answer("Explain AI", sample_documents())

    assert generator.client.models.received_model == "gemini-test-model"


def test_generator_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Prevent load_dotenv() from restoring the key from .env
    monkeypatch.setattr(
        "src.generation.load_dotenv",
        lambda: None,
    )

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        AnswerGenerator()