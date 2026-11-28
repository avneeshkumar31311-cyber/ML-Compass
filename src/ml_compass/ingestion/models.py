"""Structured data models for PDF document ingestion."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Extracted text and metadata for a single non-empty PDF page."""

    text: str
    source: str
    page_number: int

    def __post_init__(self) -> None:
        """Validate page metadata invariants."""
        if self.page_number < 1:
            raise ValueError("page_number must be one-indexed (>= 1).")
        if not self.source:
            raise ValueError("source must be a non-empty filename.")


@dataclass(frozen=True, slots=True)
class PDFIngestionResult:
    """Aggregated ingestion output for a processed PDF document."""

    source: str
    total_pages: int
    pages: tuple[ExtractedPage, ...]
    skipped_page_numbers: tuple[int, ...]
