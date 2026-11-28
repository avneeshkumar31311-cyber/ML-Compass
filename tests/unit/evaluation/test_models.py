"""Unit tests for EvaluationQuery and RetrievalMetrics (src/ml_compass/evaluation/models.py)."""

from dataclasses import FrozenInstanceError
import math

import pytest

from src.ml_compass.evaluation.models import EvaluationQuery, RetrievalMetrics


# ---------------------------------------------------------------------------
# EvaluationQuery tests
# ---------------------------------------------------------------------------


def test_evaluation_query_valid_construction() -> None:
    """Valid EvaluationQuery stores all fields accurately."""
    eq = EvaluationQuery(
        query_id="q-001",
        query="What is gradient descent?",
        relevant_chunk_ids=frozenset({"opt.pdf::p1::c1", "opt.pdf::p2::c1"}),
    )

    assert eq.query_id == "q-001"
    assert eq.query == "What is gradient descent?"
    assert eq.relevant_chunk_ids == frozenset({"opt.pdf::p1::c1", "opt.pdf::p2::c1"})


@pytest.mark.parametrize("bad_id", ["", "   ", "\t\n", 123, None])
def test_evaluation_query_rejects_invalid_query_id(bad_id: object) -> None:
    """Empty, whitespace-only, or non-string query_id raises ValueError."""
    with pytest.raises(ValueError, match="query_id"):
        EvaluationQuery(
            query_id=bad_id,  # type: ignore[arg-type]
            query="Valid query",
            relevant_chunk_ids=frozenset({"c1"}),
        )


@pytest.mark.parametrize("bad_query", ["", "   ", "\n", 42, None])
def test_evaluation_query_rejects_invalid_query_text(bad_query: object) -> None:
    """Empty, whitespace-only, or non-string query raises ValueError."""
    with pytest.raises(ValueError, match="EvaluationQuery.query"):
        EvaluationQuery(
            query_id="q-1",
            query=bad_query,  # type: ignore[arg-type]
            relevant_chunk_ids=frozenset({"c1"}),
        )


def test_evaluation_query_rejects_empty_relevant_chunk_ids() -> None:
    """Empty frozenset for relevant_chunk_ids raises ValueError."""
    with pytest.raises(ValueError, match="at least one ID"):
        EvaluationQuery(
            query_id="q-1",
            query="Valid query",
            relevant_chunk_ids=frozenset(),
        )


@pytest.mark.parametrize("bad_collection", [{"c1"}, ["c1"], ("c1",), "c1", None])
def test_evaluation_query_rejects_non_frozenset_relevant_ids(
    bad_collection: object,
) -> None:
    """Non-frozenset relevant_chunk_ids collections raise ValueError."""
    with pytest.raises(ValueError, match="frozenset"):
        EvaluationQuery(
            query_id="q-1",
            query="Valid query",
            relevant_chunk_ids=bad_collection,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_item", ["", "  ", "\n", 99, None])
def test_evaluation_query_rejects_invalid_individual_relevant_ids(
    bad_item: object,
) -> None:
    """Empty, whitespace-only, or non-string items inside relevant_chunk_ids raise ValueError."""
    with pytest.raises(ValueError, match="relevant_chunk_ids item"):
        EvaluationQuery(
            query_id="q-1",
            query="Valid query",
            relevant_chunk_ids=frozenset({bad_item}),  # type: ignore[arg-type]
        )


def test_evaluation_query_is_frozen() -> None:
    """EvaluationQuery instances are immutable."""
    eq = EvaluationQuery(
        query_id="q-1",
        query="Valid query",
        relevant_chunk_ids=frozenset({"c1"}),
    )
    with pytest.raises(FrozenInstanceError):
        eq.query = "Changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RetrievalMetrics tests
# ---------------------------------------------------------------------------


def test_retrieval_metrics_valid_construction_and_boundaries() -> None:
    """Valid metrics within [0.0, 1.0] (including 0.0 and 1.0) are accepted."""
    metrics = RetrievalMetrics(
        precision_at_k=0.0,
        recall_at_k=1.0,
        reciprocal_rank_at_k=0.5,
        hit_rate_at_k=1.0,
    )
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank_at_k == 0.5
    assert metrics.hit_rate_at_k == 1.0


@pytest.mark.parametrize("bad_val", [-0.01, -1.0, 1.01, 2.5])
def test_retrieval_metrics_rejects_out_of_range_values(bad_val: float) -> None:
    """Values outside [0.0, 1.0] raise ValueError."""
    for field in (
        "precision_at_k",
        "recall_at_k",
        "reciprocal_rank_at_k",
        "hit_rate_at_k",
    ):
        kwargs = {
            "precision_at_k": 0.5,
            "recall_at_k": 0.5,
            "reciprocal_rank_at_k": 0.5,
            "hit_rate_at_k": 1.0,
            field: bad_val,
        }
        with pytest.raises(ValueError, match=field):
            RetrievalMetrics(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_retrieval_metrics_rejects_nan_and_infinity(bad_val: float) -> None:
    """NaN and ±inf raise ValueError."""
    with pytest.raises(ValueError, match="precision_at_k"):
        RetrievalMetrics(
            precision_at_k=bad_val,
            recall_at_k=0.5,
            reciprocal_rank_at_k=0.5,
            hit_rate_at_k=1.0,
        )


@pytest.mark.parametrize("bad_val", [True, False, "0.5", None, [0.5]])
def test_retrieval_metrics_rejects_booleans_and_non_numeric_values(
    bad_val: object,
) -> None:
    """Booleans and non-numeric values raise ValueError."""
    with pytest.raises(ValueError, match="recall_at_k"):
        RetrievalMetrics(
            precision_at_k=0.5,
            recall_at_k=bad_val,  # type: ignore[arg-type]
            reciprocal_rank_at_k=0.5,
            hit_rate_at_k=1.0,
        )


@pytest.mark.parametrize(
    "field",
    ["precision_at_k", "recall_at_k", "reciprocal_rank_at_k", "hit_rate_at_k"],
)
def test_retrieval_metrics_rejects_overflow_integers_with_chained_value_error(
    field: str,
) -> None:
    """Oversized integers (10**400) raise field-specific ValueError chained from OverflowError."""
    kwargs = {
        "precision_at_k": 0.5,
        "recall_at_k": 0.5,
        "reciprocal_rank_at_k": 0.5,
        "hit_rate_at_k": 1.0,
        field: 10**400,
    }
    with pytest.raises(ValueError, match=field) as exc_info:
        RetrievalMetrics(**kwargs)  # type: ignore[arg-type]
    assert isinstance(exc_info.value.__cause__, OverflowError)


def test_retrieval_metrics_is_frozen() -> None:
    """RetrievalMetrics instances are immutable."""
    metrics = RetrievalMetrics(0.5, 0.5, 0.5, 1.0)
    with pytest.raises(FrozenInstanceError):
        metrics.precision_at_k = 0.0  # type: ignore[misc]
