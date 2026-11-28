"""Structured data models for dense retrieval results in ML Compass."""

from dataclasses import dataclass
import math
from numbers import Real

from src.ml_compass.chunking.models import TextChunk

_SCORE_TOLERANCE = 1e-9


def _validate_finite_number(value: object, field_name: str) -> float:
    """Ensure ``value`` is a finite real number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            f"RetrievedChunk.{field_name} must be a finite numeric value, "
            f"got {value!r}."
        )
    try:
        numeric_value = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"RetrievedChunk.{field_name} is too large to represent as a "
            f"finite float, got {value!r}."
        ) from exc
    if not math.isfinite(numeric_value):
        raise ValueError(
            f"RetrievedChunk.{field_name} must be finite (not NaN or infinity), "
            f"got {value!r}."
        )
    return numeric_value


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A single ranked chunk returned by the dense retrieval service.

    Attributes:
        id:               Deterministic vector-store chunk identifier.
        chunk:            Original ``TextChunk`` preserving ``source``,
                          ``page_number``, and ``chunk_index``.
        rank:             One-indexed retrieval position (``>= 1``).
        distance:         Cosine distance returned by ChromaDB (lower is closer).
        similarity_score: Derived cosine similarity (``1.0 - distance``); not a
                          probability or calibrated confidence score.
    """

    id: str
    chunk: TextChunk
    rank: int
    distance: float
    similarity_score: float

    def __post_init__(self) -> None:
        """Enforce retrieval result invariants and numerical consistency."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("RetrievedChunk.id must be a non-empty string.")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("RetrievedChunk.rank must be a positive integer (>= 1).")

        distance_val = _validate_finite_number(self.distance, "distance")
        similarity_val = _validate_finite_number(
            self.similarity_score, "similarity_score"
        )

        expected_similarity = 1.0 - distance_val
        if not math.isclose(
            similarity_val,
            expected_similarity,
            rel_tol=_SCORE_TOLERANCE,
            abs_tol=_SCORE_TOLERANCE,
        ):
            raise ValueError(
                f"RetrievedChunk.similarity_score ({self.similarity_score!r}) "
                f"must match 1.0 - distance ({expected_similarity!r})."
            )
