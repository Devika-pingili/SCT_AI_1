
import pytest

from evaluation.evaluate_retrieval import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank,
    evaluate_retrieval,
)


def test_precision_at_k():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"a", "c"}

    assert precision_at_k(retrieved, relevant, 5) == 0.4


def test_recall_at_k():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"a", "c"}

    assert recall_at_k(retrieved, relevant, 5) == 1.0


def test_mean_reciprocal_rank():
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}

    assert mean_reciprocal_rank(retrieved, relevant) == 0.5


def test_mrr_returns_zero_when_no_relevant_result():
    retrieved = ["a", "b", "c"]
    relevant = {"x"}

    assert mean_reciprocal_rank(retrieved, relevant) == 0.0


def test_evaluate_retrieval():
    data = [
        {
            "retrieved": ["a", "b", "c"],
            "relevant": {"a", "c"},
        },
        {
            "retrieved": ["b", "a", "d"],
            "relevant": {"b"},
        },
    ]

    results = evaluate_retrieval(data, k=3)

    assert results["Precision@3"] == pytest.approx(0.5)
    assert results["Recall@3"] == pytest.approx(1.0)
    assert results["MRR"] == pytest.approx(1.0)


def test_evaluation_rejects_invalid_k():
    with pytest.raises(ValueError):
        evaluate_retrieval([], k=0)


def test_evaluation_rejects_empty_dataset():
    with pytest.raises(ValueError):
        evaluate_retrieval([], k=5)
