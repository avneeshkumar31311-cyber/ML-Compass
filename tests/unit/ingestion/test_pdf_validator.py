"""Unit tests for PDF input validation."""

from pathlib import Path

import pymupdf
import pytest

from src.ml_compass.ingestion import (
    InvalidPDFError,
    PDFIngestionError,
    extract_pdf_pages,
    validate_pdf_file,
)


def _write_minimal_pdf(target: Path, text: str = "Sample ML content") -> Path:
    """Create a valid single-page PDF at ``target`` using PyMuPDF."""
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((72, 72), text)
        document.save(target)
    finally:
        document.close()
    return target


def test_validate_pdf_file_accepts_valid_string_path(tmp_path: Path) -> None:
    """A valid PDF path passed as a string returns a matching Path."""
    pdf_path = _write_minimal_pdf(tmp_path / "valid.pdf")

    validated = validate_pdf_file(str(pdf_path))

    assert isinstance(validated, Path)
    assert validated == pdf_path


def test_validate_pdf_file_accepts_path_object(tmp_path: Path) -> None:
    """A valid PDF path passed as a Path object returns a matching Path."""
    pdf_path = _write_minimal_pdf(tmp_path / "valid_path_obj.pdf")

    validated = validate_pdf_file(pdf_path)

    assert isinstance(validated, Path)
    assert validated == pdf_path


def test_validate_pdf_file_expands_user_home_notation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User home notation (~) is expanded against the home directory."""
    monkeypatch.setenv("HOME", str(tmp_path))
    pdf_path = _write_minimal_pdf(tmp_path / "notes.pdf")

    validated = validate_pdf_file("~/notes.pdf")

    assert validated == pdf_path


def test_validate_pdf_file_accepts_uppercase_pdf_extension(tmp_path: Path) -> None:
    """Extension validation is case-insensitive for .PDF files."""
    pdf_path = _write_minimal_pdf(tmp_path / "LECTURE.PDF")

    validated = validate_pdf_file(pdf_path)

    assert validated == pdf_path


def test_validate_pdf_file_rejects_missing_file(tmp_path: Path) -> None:
    """Missing files raise InvalidPDFError with a descriptive message."""
    missing_path = tmp_path / "does_not_exist.pdf"

    with pytest.raises(InvalidPDFError) as exc_info:
        validate_pdf_file(missing_path)

    assert isinstance(exc_info.value, PDFIngestionError)
    assert "does_not_exist.pdf" in str(exc_info.value)
    assert "not found" in str(exc_info.value).lower()


def test_validate_pdf_file_rejects_directory_path(tmp_path: Path) -> None:
    """Directories—even with a .pdf suffix—are rejected with InvalidPDFError."""
    directory_path = tmp_path / "folder.pdf"
    directory_path.mkdir()

    with pytest.raises(InvalidPDFError) as exc_info:
        validate_pdf_file(directory_path)

    assert "folder.pdf" in str(exc_info.value)
    assert "not a regular file" in str(exc_info.value).lower()


def test_validate_pdf_file_rejects_incorrect_extension(tmp_path: Path) -> None:
    """Non-PDF extensions raise InvalidPDFError."""
    text_file = tmp_path / "notes.txt"
    text_file.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(InvalidPDFError) as exc_info:
        validate_pdf_file(text_file)

    assert "notes.txt" in str(exc_info.value)
    assert ".pdf" in str(exc_info.value).lower()


def test_validate_pdf_file_rejects_zero_byte_file(tmp_path: Path) -> None:
    """Zero-byte .pdf files raise InvalidPDFError."""
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")

    with pytest.raises(InvalidPDFError) as exc_info:
        validate_pdf_file(empty_pdf)

    assert "empty.pdf" in str(exc_info.value)
    assert "empty" in str(exc_info.value).lower()


def test_pdf_extension_with_invalid_contents_fails_during_ingestion(
    tmp_path: Path,
) -> None:
    """A .pdf file with non-PDF contents passes path validation but fails in loader."""
    fake_pdf = tmp_path / "disguised.pdf"
    fake_pdf.write_text("This is plain text, not a PDF.", encoding="utf-8")

    validated = validate_pdf_file(fake_pdf)
    assert validated == fake_pdf

    with pytest.raises(InvalidPDFError) as exc_info:
        extract_pdf_pages(fake_pdf)

    assert "disguised.pdf" in str(exc_info.value)
    assert "valid pdf" in str(exc_info.value).lower()


@pytest.mark.parametrize("bad_input", ["", "   ", None, 123])
def test_validate_pdf_file_rejects_empty_or_invalid_inputs(bad_input: object) -> None:
    """Empty strings and non-path types raise InvalidPDFError."""
    with pytest.raises(InvalidPDFError):
        validate_pdf_file(bad_input)  # type: ignore[arg-type]
