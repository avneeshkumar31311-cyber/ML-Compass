"""Structured data models for text chunking in ML Compass."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A single retrieval-sized text chunk derived from one PDF page.

    Each chunk carries full provenance: the original source filename,
    the one-indexed page it was extracted from, and the one-indexed
    position of this chunk within that page.

    Attributes:
        text:        The chunk's text content. Must not be empty or
                     whitespace-only.
        source:      Original PDF filename (basename only, e.g.
                     ``"paper.pdf"``). Must be non-empty.
        page_number: One-indexed page number this chunk originates from.
                     Must be >= 1.
        chunk_index: One-indexed position of this chunk within its page.
                     Resets to 1 for each new page. Must be >= 1.
    """

    text: str
    source: str
    page_number: int
    chunk_index: int
    document_id: str | None = None

    def __post_init__(self) -> None:
        """Enforce chunk metadata invariants."""
        if not self.text or not self.text.strip():
            raise ValueError("TextChunk.text must not be empty or whitespace-only.")
        if not self.source:
            raise ValueError("TextChunk.source must be a non-empty filename.")
        if self.page_number < 1:
            raise ValueError("TextChunk.page_number must be one-indexed (>= 1).")
        if self.chunk_index < 1:
            raise ValueError("TextChunk.chunk_index must be one-indexed (>= 1).")
        if self.document_id is not None and (
            not isinstance(self.document_id, str) or not self.document_id.strip()
        ):
            raise ValueError(
                "TextChunk.document_id must be a non-empty string when provided."
            )
