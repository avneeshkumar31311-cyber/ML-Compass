"""Unit tests for pure retrieval metric functions (src/ml_compass/evaluation/retrieval_metrics.py)."""

import pytest

from src.ml_compass.evaluation.exceptions import InvalidEvaluationRequestError
from src.ml_compass.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_known_numerical_example_at_k3() -> None:
    """Verify exact Precision@3, Recall@3, MRR@3, and Hit Rate@3."""
    retrieved = ["chunk-A", "chunk-B", "chunk-C", "chunk-D"]
    relevant = {"chunk-B", "chunk-D", "chunk-E"}

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 2)
    assert hit_rate_at_k(retrieved, relevant, k=3) == 1.0

    metrics = calculate_retrieval_metrics(retrieved, relevant, k=3)
    assert metrics.precision_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank_at_k == pytest.approx(1 / 2)
    assert metrics.hit_rate_at_k == 1.0


def test_first_result_relevant() -> None:
    """Relevant result at rank 1 yields MRR=1.0 and Hit Rate=1.0."""
    metrics = calculate_retrieval_metrics(["c1", "c2", "c3"], {"c1", "c4"}, k=3)
    assert metrics.precision_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == pytest.approx(0.5)
    assert metrics.reciprocal_rank_at_k == 1.0
    assert metrics.hit_rate_at_k == 1.0


def test_relevant_result_at_exact_rank_k() -> None:
    """Relevant result at rank K is included in top-K metrics."""
    metrics = calculate_retrieval_metrics(["a", "b", "c"], {"c"}, k=3)
    assert metrics.precision_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank_at_k == pytest.approx(1 / 3)
    assert metrics.hit_rate_at_k == 1.0


def test_relevant_result_beyond_k_scores_zero() -> None:
    """Relevant items appearing after rank K are ignored."""
    metrics = calculate_retrieval_metrics(["a", "b", "c", "target"], {"target"}, k=3)
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank_at_k == 0.0
    assert metrics.hit_rate_at_k == 0.0


def test_no_relevant_result_scores_zero() -> None:
    """When no retrieved ID is relevant, all four metrics equal 0.0."""
    metrics = calculate_retrieval_metrics(["a", "b", "c"], {"x", "y"}, k=3)
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank_at_k == 0.0
    assert metrics.hit_rate_at_k == 0.0


def test_empty_retrieved_results_return_zero_for_all_metrics() -> None:
    """Empty retrieved_ids yields 0.0 across all individual and combined functions."""
    relevant = {"c1", "c2"}
    assert precision_at_k([], relevant, k=3) == 0.0
    assert recall_at_k([], relevant, k=3) == 0.0
    assert reciprocal_rank_at_k([], relevant, k=3) == 0.0
    assert hit_rate_at_k([], relevant, k=3) == 0.0

    metrics = calculate_retrieval_metrics([], relevant, k=3)
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank_at_k == 0.0
    assert metrics.hit_rate_at_k == 0.0


def test_fewer_results_than_k_still_divides_precision_by_k() -> None:
    """Precision@K divides by K even when fewer than K results are returned."""
    metrics = calculate_retrieval_metrics(["c1"], {"c1"}, k=4)
    assert metrics.precision_at_k == pytest.approx(0.25)
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank_at_k == 1.0
    assert metrics.hit_rate_at_k == 1.0


def test_duplicate_retrieved_ids_not_rewarded_twice_and_mrr_keeps_rank() -> None:
    """Duplicate relevant IDs count once for Precision/Recall while MRR preserves original rank."""
    retrieved = ["irrel", "rel-1", "rel-1", "rel-1"]
    relevant = {"rel-1", "rel-2"}

    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(1 / 4)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(0.5)
    assert reciprocal_rank_at_k(retrieved, relevant, k=4) == pytest.approx(1 / 2)
    assert hit_rate_at_k(retrieved, relevant, k=4) == 1.0

    metrics = calculate_retrieval_metrics(retrieved, relevant, k=4)
    assert metrics.precision_at_k == pytest.approx(1 / 4)
    assert metrics.recall_at_k == pytest.approx(0.5)
    assert metrics.reciprocal_rank_at_k == pytest.approx(1 / 2)
    assert metrics.hit_rate_at_k == 1.0


def test_generator_inputs_are_supported() -> None:
    """Generator iterables for retrieved_ids and relevant_ids work cleanly."""
    ret_gen = (cid for cid in ["a", "b", "c"])
    rel_gen = (cid for cid in ["b"])
    metrics = calculate_retrieval_metrics(ret_gen, rel_gen, k=3)
    assert metrics.precision_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank_at_k == 0.5
    assert metrics.hit_rate_at_k == 1.0


@pytest.mark.parametrize("bad_k", [0, -1, -5, True, False, 1.5, "3", None])
def test_invalid_k_values_raise_error(bad_k: object) -> None:
    """Zero, negative, boolean, float, string, and None k values raise InvalidEvaluationRequestError."""
    with pytest.raises(InvalidEvaluationRequestError):
        calculate_retrieval_metrics(["a"], {"a"}, k=bad_k)  # type: ignore[arg-type]


def test_empty_relevant_ids_raises_error() -> None:
    """Empty relevant_ids raises InvalidEvaluationRequestError."""
    with pytest.raises(InvalidEvaluationRequestError, match="relevant_ids must not be empty"):
        calculate_retrieval_metrics(["a"], set(), k=1)


@pytest.mark.parametrize("bad_collection", ["chunk-1", b"chunk-1", 123, None])
def test_invalid_id_collections_raise_error(bad_collection: object) -> None:
    """Non-iterable or str/bytes ID collections raise InvalidEvaluationRequestError."""
    with pytest.raises(InvalidEvaluationRequestError):
        precision_at_k(bad_collection, {"c1"}, k=1)  # type: ignore[arg-type]
    with pytest.raises(InvalidEvaluationRequestError):
        recall_at_k(["c1"], bad_collection, k=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_id", ["", "   ", "\n\t", 123, None])
def test_invalid_individual_ids_raise_error(bad_id: object) -> None:
    """Non-string or whitespace-only IDs raise InvalidEvaluationRequestError."""
    with pytest.raises(InvalidEvaluationRequestError):
        hit_rate_at_k([bad_id], {"c1"}, k=1)  # type: ignore[list-item]
    with pytest.raises(InvalidEvaluationRequestError):
        reciprocal_rank_at_k(["c1"], {bad_id}, k=1)  # type: ignore[arg-type]
