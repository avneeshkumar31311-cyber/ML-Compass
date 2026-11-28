"""PDF text extraction using PyMuPDF."""

from pathlib import Path

import pymupdf

from src.ml_compass.ingestion.exceptions import (
    EncryptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
)
from src.ml_compass.ingestion.models import ExtractedPage, PDFIngestionResult
from src.ml_compass.ingestion.pdf_validator import validate_pdf_file


def _clean_page_text(raw_text: str) -> str:
    """Strip leading/trailing whitespace while preserving internal line breaks."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def extract_pdf_pages(file_path: str | Path) -> PDFIngestionResult:
    """Validate and extract page-level text from a PDF file.

    Args:
        file_path: Path to the target PDF document.

    Returns:
        A ``PDFIngestionResult`` containing extracted one-indexed pages,
        original filename metadata, total page count, and any skipped empty
        page numbers.

    Raises:
        InvalidPDFError: If the file fails validation, is corrupted, is not a
            valid PDF, or contains zero pages.
        EncryptedPDFError: If the PDF requires a password to access its content.
        NoExtractableTextError: If none of the pages contain extractable text
            (for example, a scanned image-only PDF).
    """
    validated_path = validate_pdf_file(file_path)
    source_name = validated_path.name

    try:
        document = pymupdf.open(validated_path, filetype="pdf")
    except (pymupdf.EmptyFileError, pymupdf.FileDataError) as exc:
        raise InvalidPDFError(
            f"The file '{source_name}' could not be opened as a valid PDF. "
            "It may be corrupted or malformed."
        ) from exc

    try:
        if document.needs_pass:
            raise EncryptedPDFError(
                f"The PDF '{source_name}' is password-protected and cannot be processed."
            )

        if not document.is_pdf:
            raise InvalidPDFError(
                f"The file '{source_name}' is not a valid PDF document."
            )

        total_pages = document.page_count
        if total_pages == 0:
            raise InvalidPDFError(f"The PDF '{source_name}' contains no pages.")

        extracted_pages: list[ExtractedPage] = []
        skipped_page_numbers: list[int] = []

        for page_index in range(total_pages):
            page_number = page_index + 1
            try:
                page = document.load_page(page_index)
                raw_text = page.get_text("text", sort=True)
            except pymupdf.FileDataError as exc:
                raise InvalidPDFError(
                    f"Failed to read page {page_number} of '{source_name}'. "
                    "The PDF may be corrupted."
                ) from exc

            cleaned_text = _clean_page_text(raw_text)
            if not cleaned_text:
                skipped_page_numbers.append(page_number)
                continue

            extracted_pages.append(
                ExtractedPage(
                    text=cleaned_text,
                    source=source_name,
                    page_number=page_number,
                )
            )
    finally:
        document.close()

    if not extracted_pages:
        raise NoExtractableTextError(
            f"No extractable text was found in '{source_name}'. "
            "The file may be a scanned image-only PDF, and OCR is not currently supported."
        )

    return PDFIngestionResult(
        source=source_name,
        total_pages=total_pages,
        pages=tuple(extracted_pages),
        skipped_page_numbers=tuple(skipped_page_numbers),
    )
