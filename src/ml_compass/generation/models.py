"""Structured immutable data models for grounded RAG answers and citations."""

from dataclasses import dataclass

from src.ml_compass.retrieval.models import RetrievedChunk


def _validate_non_empty_str(value: object, field_name: str) -> None:
    """Ensure ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty, non-whitespace string.")


def _validate_positive_int(value: object, field_name: str) -> None:
    """Ensure ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer (>= 1).")


@dataclass(frozen=True, slots=True)
class SourceCitation:
    """Verified citation mapping a response marker back to a retrieved chunk."""

    marker: str
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int

    def __post_init__(self) -> None:
        """Enforce citation metadata invariants."""
        _validate_non_empty_str(self.marker, "SourceCitation.marker")
        _validate_non_empty_str(self.chunk_id, "SourceCitation.chunk_id")
        _validate_non_empty_str(self.source, "SourceCitation.source")
        _validate_positive_int(self.page_number, "SourceCitation.page_number")
        _validate_positive_int(self.chunk_index, "SourceCitation.chunk_index")


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    """Structured RAG response containing answer text, citations, and provenance."""

    question: str
    answer: str
    citations: tuple[SourceCitation, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    is_abstention: bool
    model_name: str

    def __post_init__(self) -> None:
        """Enforce grounded answer invariants."""
        _validate_non_empty_str(self.question, "GroundedAnswer.question")
        _validate_non_empty_str(self.answer, "GroundedAnswer.answer")
        _validate_non_empty_str(self.model_name, "GroundedAnswer.model_name")

        if not isinstance(self.is_abstention, bool):
            raise ValueError("GroundedAnswer.is_abstention must be a boolean.")
        if not isinstance(self.citations, tuple):
            raise ValueError("GroundedAnswer.citations must be a tuple.")
        if not all(isinstance(c, SourceCitation) for c in self.citations):
            raise ValueError(
                "GroundedAnswer.citations must contain only SourceCitation instances."
            )
        if not isinstance(self.retrieved_chunks, tuple):
            raise ValueError("GroundedAnswer.retrieved_chunks must be a tuple.")
        if not all(isinstance(r, RetrievedChunk) for r in self.retrieved_chunks):
            raise ValueError(
                "GroundedAnswer.retrieved_chunks must contain only RetrievedChunk instances."
            )
        if self.is_abstention and self.citations:
            raise ValueError(
                "GroundedAnswer.citations must be empty when is_abstention is True."
            )
        if not self.is_abstention and not self.citations:
            raise ValueError(
                "GroundedAnswer.citations must not be empty when is_abstention is False."
            )

        expected_by_marker = {
            f"[S{idx}]": chunk
            for idx, chunk in enumerate(self.retrieved_chunks, start=1)
        }
        seen_markers: set[str] = set()

        for citation in self.citations:
            if citation.marker not in expected_by_marker:
                raise ValueError(
                    f"Citation marker {citation.marker!r} is malformed, unknown, "
                    "or out of range for retrieved_chunks."
                )
            if citation.marker in seen_markers:
                raise ValueError(
                    f"Duplicate citation marker {citation.marker!r} in "
                    "GroundedAnswer.citations."
                )
            seen_markers.add(citation.marker)

            expected = expected_by_marker[citation.marker]
            if (
                citation.chunk_id != expected.id
                or citation.source != expected.chunk.source
                or citation.page_number != expected.chunk.page_number
                or citation.chunk_index != expected.chunk.chunk_index
            ):
                raise ValueError(
                    f"Citation {citation.marker} provenance does not match "
                    f"retrieved chunk {expected.id!r}."
                )
