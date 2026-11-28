"""Unit tests for RetrievedChunk defensive validation (src/ml_compass/retrieval/models.py)."""

from dataclasses import FrozenInstanceError
import math

import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.retrieval.models import RetrievedChunk


def _sample_chunk() -> TextChunk:
    return TextChunk(
        text="Gradient Descent minimizes the loss function.",
        source="ml_notes.pdf",
        page_number=2,
        chunk_index=1,
    )


def test_retrieved_chunk_valid_construction() -> None:
    """Valid RetrievedChunk stores all fields accurately."""
    chunk = _sample_chunk()
    result = RetrievedChunk(
        id="ml_notes.pdf::p2::c1",
        chunk=chunk,
        rank=1,
        distance=0.25,
        similarity_score=0.75,
    )

    assert result.id == "ml_notes.pdf::p2::c1"
    assert result.chunk == chunk
    assert result.rank == 1
    assert result.distance == 0.25
    assert result.similarity_score == 0.75


@pytest.mark.parametrize("bad_id", ["", "   ", "\n\t"])
def test_retrieved_chunk_rejects_empty_and_whitespace_ids(bad_id: str) -> None:
    """Empty and whitespace-only IDs raise ValueError."""
    with pytest.raises(ValueError, match="id must be a non-empty string"):
        RetrievedChunk(
            id=bad_id,
            chunk=_sample_chunk(),
            rank=1,
            distance=0.2,
            similarity_score=0.8,
        )


@pytest.mark.parametrize("bad_rank", [0, -1, -10])
def test_retrieved_chunk_rejects_zero_and_negative_ranks(bad_rank: int) -> None:
    """Zero and negative ranks raise ValueError."""
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=bad_rank,
            distance=0.2,
            similarity_score=0.8,
        )


def test_retrieved_chunk_rejects_boolean_rank() -> None:
    """Boolean rank (True/False) is rejected with ValueError."""
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=True,  # type: ignore[arg-type]
            distance=0.2,
            similarity_score=0.8,
        )


def test_retrieved_chunk_rejects_nan_and_infinite_distance() -> None:
    """NaN, +inf, and -inf distances raise ValueError."""
    for bad_distance in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="distance must be finite"):
            RetrievedChunk(
                id="doc.pdf::p1::c1",
                chunk=_sample_chunk(),
                rank=1,
                distance=bad_distance,
                similarity_score=0.8,
            )


def test_retrieved_chunk_rejects_nan_and_infinite_similarity() -> None:
    """NaN, +inf, and -inf similarity_score values raise ValueError."""
    for bad_similarity in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="similarity_score must be finite"):
            RetrievedChunk(
                id="doc.pdf::p1::c1",
                chunk=_sample_chunk(),
                rank=1,
                distance=0.2,
                similarity_score=bad_similarity,
            )


@pytest.mark.parametrize("bad_value", ["0.2", None, [0.2], True, False])
def test_retrieved_chunk_rejects_non_numeric_and_boolean_distance(bad_value: object) -> None:
    """Non-numeric and boolean distance values raise ValueError."""
    with pytest.raises(ValueError, match="distance must be a finite numeric value"):
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=1,
            distance=bad_value,  # type: ignore[arg-type]
            similarity_score=0.8,
        )


@pytest.mark.parametrize("bad_value", ["0.8", None, [0.8], True, False])
def test_retrieved_chunk_rejects_non_numeric_and_boolean_similarity(bad_value: object) -> None:
    """Non-numeric and boolean similarity_score values raise ValueError."""
    with pytest.raises(ValueError, match="similarity_score must be a finite numeric value"):
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=1,
            distance=0.2,
            similarity_score=bad_value,  # type: ignore[arg-type]
        )


def test_retrieved_chunk_rejects_inconsistent_distance_and_similarity() -> None:
    """Mismatched distance and similarity_score raise ValueError."""
    with pytest.raises(ValueError, match="must match 1.0 - distance"):
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=1,
            distance=0.25,
            similarity_score=0.50,
        )


def test_retrieved_chunk_accepts_floating_point_values_within_tolerance() -> None:
    """Values within math.isclose() tolerance (1e-9) are accepted."""
    result = RetrievedChunk(
        id="doc.pdf::p1::c1",
        chunk=_sample_chunk(),
        rank=1,
        distance=0.3,
        similarity_score=(1.0 - 0.3) + 1e-12,
    )
    assert math.isclose(result.similarity_score, 0.7, rel_tol=1e-9, abs_tol=1e-9)

    zero_sim = RetrievedChunk(
        id="doc.pdf::p1::c1",
        chunk=_sample_chunk(),
        rank=1,
        distance=1.0,
        similarity_score=1e-12,
    )
    assert zero_sim.distance == 1.0


def test_retrieved_chunk_is_frozen() -> None:
    """RetrievedChunk instances are immutable (frozen=True)."""
    result = RetrievedChunk(
        id="doc.pdf::p1::c1",
        chunk=_sample_chunk(),
        rank=1,
        distance=0.2,
        similarity_score=0.8,
    )
    with pytest.raises(FrozenInstanceError):
        result.rank = 2  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.similarity_score = 0.9  # type: ignore[misc]


def test_retrieved_chunk_rejects_overflow_integers_with_chained_value_error() -> None:
    """Oversized integers (e.g. 10**400) raise ValueError chained from OverflowError."""
    oversized = 10**400

    with pytest.raises(ValueError, match="distance") as dist_exc:
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=1,
            distance=oversized,
            similarity_score=0.8,
        )
    assert isinstance(dist_exc.value.__cause__, OverflowError)

    with pytest.raises(ValueError, match="similarity_score") as sim_exc:
        RetrievedChunk(
            id="doc.pdf::p1::c1",
            chunk=_sample_chunk(),
            rank=1,
            distance=0.2,
            similarity_score=oversized,
        )
    assert isinstance(sim_exc.value.__cause__, OverflowError)
