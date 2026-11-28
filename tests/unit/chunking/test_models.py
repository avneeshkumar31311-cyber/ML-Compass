"""Unit tests for the TextChunk dataclass (src/ml_compass/chunking/models.py)."""

from dataclasses import FrozenInstanceError

import pytest

from src.ml_compass.chunking.models import TextChunk


# ---------------------------------------------------------------------------
# Valid construction
# ---------------------------------------------------------------------------


def test_text_chunk_valid_creation_stores_all_fields() -> None:
    """A well-formed TextChunk stores every field exactly as given."""
    chunk = TextChunk(
        text="Gradient Descent minimizes the loss function.",
        source="ml_notes.pdf",
        page_number=1,
        chunk_index=1,
    )

    assert chunk.text == "Gradient Descent minimizes the loss function."
    assert chunk.source == "ml_notes.pdf"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 1


def test_text_chunk_accepts_page_number_one() -> None:
    """page_number=1 is the minimum valid one-indexed value."""
    chunk = TextChunk(text="Backpropagation.", source="paper.pdf", page_number=1, chunk_index=1)
    assert chunk.page_number == 1


def test_text_chunk_accepts_large_page_number() -> None:
    """Large page numbers are accepted."""
    chunk = TextChunk(text="Long document page.", source="book.pdf", page_number=999, chunk_index=1)
    assert chunk.page_number == 999


def test_text_chunk_accepts_chunk_index_one() -> None:
    """chunk_index=1 is the minimum valid one-indexed value."""
    chunk = TextChunk(text="First chunk.", source="doc.pdf", page_number=1, chunk_index=1)
    assert chunk.chunk_index == 1


def test_text_chunk_accepts_large_chunk_index() -> None:
    """Large chunk indexes are accepted."""
    chunk = TextChunk(text="Late chunk.", source="doc.pdf", page_number=1, chunk_index=50)
    assert chunk.chunk_index == 50


def test_text_chunk_preserves_multiline_text() -> None:
    """Multi-line text is stored without modification."""
    text = "Line one.\nLine two.\nLine three."
    chunk = TextChunk(text=text, source="notes.pdf", page_number=2, chunk_index=3)
    assert chunk.text == text


def test_text_chunk_repr_includes_all_fields() -> None:
    """The dataclass repr contains all four field names."""
    chunk = TextChunk(text="hello", source="f.pdf", page_number=1, chunk_index=1)
    r = repr(chunk)
    assert "text=" in r
    assert "source=" in r
    assert "page_number=" in r
    assert "chunk_index=" in r


def test_text_chunk_equality_on_identical_values() -> None:
    """Two TextChunks with identical field values compare equal."""
    a = TextChunk(text="X_train", source="ml.pdf", page_number=3, chunk_index=2)
    b = TextChunk(text="X_train", source="ml.pdf", page_number=3, chunk_index=2)
    assert a == b


def test_text_chunk_inequality_when_text_differs() -> None:
    """Two TextChunks with different text are not equal."""
    a = TextChunk(text="alpha", source="ml.pdf", page_number=1, chunk_index=1)
    b = TextChunk(text="beta", source="ml.pdf", page_number=1, chunk_index=1)
    assert a != b


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


def test_text_chunk_is_immutable_text() -> None:
    """Assigning to .text raises FrozenInstanceError."""
    chunk = TextChunk(text="Original.", source="doc.pdf", page_number=1, chunk_index=1)
    with pytest.raises(FrozenInstanceError):
        chunk.text = "Modified."  # type: ignore[misc]


def test_text_chunk_is_immutable_source() -> None:
    """Assigning to .source raises FrozenInstanceError."""
    chunk = TextChunk(text="Content.", source="original.pdf", page_number=1, chunk_index=1)
    with pytest.raises(FrozenInstanceError):
        chunk.source = "other.pdf"  # type: ignore[misc]


def test_text_chunk_is_immutable_page_number() -> None:
    """Assigning to .page_number raises FrozenInstanceError."""
    chunk = TextChunk(text="Content.", source="doc.pdf", page_number=1, chunk_index=1)
    with pytest.raises(FrozenInstanceError):
        chunk.page_number = 2  # type: ignore[misc]


def test_text_chunk_is_immutable_chunk_index() -> None:
    """Assigning to .chunk_index raises FrozenInstanceError."""
    chunk = TextChunk(text="Content.", source="doc.pdf", page_number=1, chunk_index=1)
    with pytest.raises(FrozenInstanceError):
        chunk.chunk_index = 2  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Text validation
# ---------------------------------------------------------------------------


def test_text_chunk_rejects_empty_string_text() -> None:
    """Empty string text raises ValueError."""
    with pytest.raises(ValueError, match="text must not be empty"):
        TextChunk(text="", source="doc.pdf", page_number=1, chunk_index=1)


def test_text_chunk_rejects_whitespace_only_text_spaces() -> None:
    """Text containing only spaces raises ValueError."""
    with pytest.raises(ValueError, match="text must not be empty"):
        TextChunk(text="     ", source="doc.pdf", page_number=1, chunk_index=1)


def test_text_chunk_rejects_whitespace_only_text_newlines() -> None:
    """Text containing only newlines raises ValueError."""
    with pytest.raises(ValueError, match="text must not be empty"):
        TextChunk(text="\n\n\n", source="doc.pdf", page_number=1, chunk_index=1)


def test_text_chunk_rejects_whitespace_only_text_mixed() -> None:
    """Text containing only mixed whitespace raises ValueError."""
    with pytest.raises(ValueError, match="text must not be empty"):
        TextChunk(text=" \t \n ", source="doc.pdf", page_number=1, chunk_index=1)


# ---------------------------------------------------------------------------
# Source validation
# ---------------------------------------------------------------------------


def test_text_chunk_rejects_empty_source() -> None:
    """Empty source raises ValueError."""
    with pytest.raises(ValueError, match="source must be a non-empty filename"):
        TextChunk(text="Content.", source="", page_number=1, chunk_index=1)


# ---------------------------------------------------------------------------
# page_number validation
# ---------------------------------------------------------------------------


def test_text_chunk_rejects_page_number_zero() -> None:
    """page_number=0 raises ValueError."""
    with pytest.raises(ValueError, match="page_number must be one-indexed"):
        TextChunk(text="Content.", source="doc.pdf", page_number=0, chunk_index=1)


def test_text_chunk_rejects_negative_page_number() -> None:
    """Negative page_number raises ValueError."""
    with pytest.raises(ValueError, match="page_number must be one-indexed"):
        TextChunk(text="Content.", source="doc.pdf", page_number=-5, chunk_index=1)


# ---------------------------------------------------------------------------
# chunk_index validation
# ---------------------------------------------------------------------------


def test_text_chunk_rejects_chunk_index_zero() -> None:
    """chunk_index=0 raises ValueError."""
    with pytest.raises(ValueError, match="chunk_index must be one-indexed"):
        TextChunk(text="Content.", source="doc.pdf", page_number=1, chunk_index=0)


def test_text_chunk_rejects_negative_chunk_index() -> None:
    """Negative chunk_index raises ValueError."""
    with pytest.raises(ValueError, match="chunk_index must be one-indexed"):
        TextChunk(text="Content.", source="doc.pdf", page_number=1, chunk_index=-1)
