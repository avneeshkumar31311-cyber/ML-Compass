"""Structured data models for retrieval evaluation in ML Compass."""

from dataclasses import dataclass
import math
from numbers import Real

from src.ml_compass.retrieval.models import RetrievedChunk


def _validate_non_empty_str(value: object, field_name: str) -> str:
    """Ensure ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty, non-whitespace string.")
    return value


def _validate_unit_metric(value: object, field_name: str) -> float:
    """Ensure ``value`` is a finite real number in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            f"RetrievalMetrics.{field_name} must be a finite float in [0.0, 1.0], "
            f"got {value!r}."
        )
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"RetrievalMetrics.{field_name} is too large to represent as a "
            f"finite float in [0.0, 1.0], got {value!r}."
        ) from exc
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(
            f"RetrievalMetrics.{field_name} must be within [0.0, 1.0], "
            f"got {value!r}."
        )
    return numeric


@dataclass(frozen=True, slots=True)
class EvaluationQuery:
    """A single labeled query with ground-truth relevant chunk IDs."""

    query_id: str
    query: str
    relevant_chunk_ids: frozenset[str]

    def __post_init__(self) -> None:
        """Validate query metadata and ground-truth relevant chunk IDs."""
        _validate_non_empty_str(self.query_id, "EvaluationQuery.query_id")
        _validate_non_empty_str(self.query, "EvaluationQuery.query")

        if not isinstance(self.relevant_chunk_ids, frozenset):
            raise ValueError(
                "EvaluationQuery.relevant_chunk_ids must be a frozenset of strings."
            )
        if not self.relevant_chunk_ids:
            raise ValueError(
                "EvaluationQuery.relevant_chunk_ids must contain at least one ID."
            )
        for chunk_id in self.relevant_chunk_ids:
            _validate_non_empty_str(
                chunk_id, "EvaluationQuery.relevant_chunk_ids item"
            )


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """IR evaluation metrics for a single query or macro-averaged report."""

    precision_at_k: float
    recall_at_k: float
    reciprocal_rank_at_k: float
    hit_rate_at_k: float

    def __post_init__(self) -> None:
        """Ensure all metric values are finite floats within [0.0, 1.0]."""
        _validate_unit_metric(self.precision_at_k, "precision_at_k")
        _validate_unit_metric(self.recall_at_k, "recall_at_k")
        _validate_unit_metric(self.reciprocal_rank_at_k, "reciprocal_rank_at_k")
        _validate_unit_metric(self.hit_rate_at_k, "hit_rate_at_k")


@dataclass(frozen=True, slots=True)
class QueryEvaluationResult:
    """Per-query retrieved chunks paired with computed IR metrics."""

    query_id: str
    query: str
    retrieved: tuple[RetrievedChunk, ...]
    metrics: RetrievalMetrics


@dataclass(frozen=True, slots=True)
class RetrievalEvaluationReport:
    """Aggregate retrieval evaluation report across a labeled query set."""

    k: int
    query_results: tuple[QueryEvaluationResult, ...]
    mean_metrics: RetrievalMetrics
    query_count: int
