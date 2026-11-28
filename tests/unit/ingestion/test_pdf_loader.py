"""Unit tests for PyMuPDF-based PDF page extraction."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.ml_compass.ingestion import (
    EncryptedPDFError,
    ExtractedPage,
    InvalidPDFError,
    NoExtractableTextError,
    PDFIngestionError,
    PDFIngestionResult,
    extract_pdf_pages,
)


def _create_pdf(path: Path, page_texts: list[str | None]) -> Path:
    """Create a PDF with one page per entry in ``page_texts``."""
    document = pymupdf.open()
    try:
        for content in page_texts:
            page = document.new_page()
            if content is not None:
                page.insert_text((72, 72), content)
        document.save(path)
    finally:
        document.close()
    return path


def _create_image_only_pdf(path: Path) -> Path:
    """Create a single-page PDF containing only a raster image and no text."""
    document = pymupdf.open()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pixmap.set_rect(pixmap.irect, (120, 120, 120))
    try:
        page = document.new_page()
        page.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pixmap)
        document.save(path)
    finally:
        document.close()
    return path


def _create_encrypted_pdf(
    path: Path,
    text: str = "Confidential study notes",
    user_pw: str = "reader-pass",
    owner_pw: str = "owner-pass",
) -> Path:
    """Create a password-protected AES-256 PDF using PyMuPDF."""
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((72, 72), text)
        document.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=user_pw,
            owner_pw=owner_pw,
        )
    finally:
        document.close()
    return path


def test_extract_single_page_pdf_returns_expected_structure_and_metadata(
    tmp_path: Path,
) -> None:
    """Single-page extraction returns accurate text, filename source, and page 1."""
    pdf_path = _create_pdf(
        tmp_path / "single_note.pdf",
        ["  Gradient descent minimizes loss.\nLearning rate controls step size.  "],
    )

    result = extract_pdf_pages(pdf_path)

    assert isinstance(result, PDFIngestionResult)
    assert result.source == "single_note.pdf"
    assert str(tmp_path) not in result.source
    assert result.total_pages == 1
    assert result.skipped_page_numbers == ()
    assert isinstance(result.pages, tuple)
    assert len(result.pages) == 1

    page = result.pages[0]
    assert isinstance(page, ExtractedPage)
    assert page.source == "single_note.pdf"
    assert page.page_number == 1
    assert page.text == "Gradient descent minimizes loss.\nLearning rate controls step size."
    assert page.text == page.text.strip()


def test_extract_multi_page_pdf_preserves_one_indexed_page_numbers(
    tmp_path: Path,
) -> None:
    """Multi-page extraction preserves page order and one-indexed page numbers."""
    pdf_path = _create_pdf(
        tmp_path / "transformers.pdf",
        [
            "Page one: Attention is all you need.",
            "Page two: Multi-head self-attention.",
            "Page three: Positional encoding.",
        ],
    )

    result = extract_pdf_pages(pdf_path)

    assert result.source == "transformers.pdf"
    assert result.total_pages == 3
    assert result.skipped_page_numbers == ()
    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert all(page.source == "transformers.pdf" for page in result.pages)
    assert "Attention is all you need." in result.pages[0].text
    assert "Multi-head self-attention." in result.pages[1].text
    assert "Positional encoding." in result.pages[2].text


def test_extract_pdf_with_blank_pages_records_skipped_page_numbers(
    tmp_path: Path,
) -> None:
    """Blank or whitespace-only pages are skipped while keeping original page numbers."""
    pdf_path = _create_pdf(
        tmp_path / "mixed_pages.pdf",
        [
            "Supervised learning overview.",
            None,
            "Cross-validation and bias-variance tradeoff.",
            "   \n\t  ",
        ],
    )

    result = extract_pdf_pages(pdf_path)

    assert result.source == "mixed_pages.pdf"
    assert result.total_pages == 4
    assert result.skipped_page_numbers == (2, 4)
    assert [page.page_number for page in result.pages] == [1, 3]
    assert "Supervised learning overview." in result.pages[0].text
    assert "Cross-validation and bias-variance tradeoff." in result.pages[1].text


def test_extract_blank_pdf_raises_no_extractable_text_error(tmp_path: Path) -> None:
    """A PDF whose pages contain only blank content raises NoExtractableTextError."""
    pdf_path = _create_pdf(tmp_path / "all_blank.pdf", [None, "   "])

    with pytest.raises(NoExtractableTextError) as exc_info:
        extract_pdf_pages(pdf_path)

    message = str(exc_info.value).lower()
    assert isinstance(exc_info.value, PDFIngestionError)
    assert "all_blank.pdf" in message
    assert "no extractable text" in message
    assert "ocr is not currently supported" in message


def test_extract_image_only_pdf_raises_no_extractable_text_error(
    tmp_path: Path,
) -> None:
    """An image-only PDF simulates a scanned file and raises NoExtractableTextError."""
    pdf_path = _create_image_only_pdf(tmp_path / "scanned.pdf")

    with pytest.raises(NoExtractableTextError) as exc_info:
        extract_pdf_pages(pdf_path)

    message = str(exc_info.value).lower()
    assert "scanned.pdf" in message
    assert "scanned" in message
    assert "ocr is not currently supported" in message


def test_extract_encrypted_pdf_raises_encrypted_pdf_error(tmp_path: Path) -> None:
    """Password-protected PDFs raise EncryptedPDFError."""
    pdf_path = _create_encrypted_pdf(tmp_path / "locked.pdf")

    with pytest.raises(EncryptedPDFError) as exc_info:
        extract_pdf_pages(pdf_path)

    message = str(exc_info.value).lower()
    assert isinstance(exc_info.value, PDFIngestionError)
    assert "locked.pdf" in message
    assert "password-protected" in message


@pytest.mark.parametrize(
    "payload",
    [
        b"Not a PDF at all",
        b"%PDF-1.7\n%corrupted-body-without-xref-or-pages",
    ],
)
def test_extract_corrupted_pdf_raises_invalid_pdf_error(
    tmp_path: Path, payload: bytes
) -> None:
    """Corrupted or non-PDF files with a .pdf extension raise InvalidPDFError."""
    corrupted_pdf = tmp_path / "corrupted.pdf"
    corrupted_pdf.write_bytes(payload)

    with pytest.raises(InvalidPDFError) as exc_info:
        extract_pdf_pages(corrupted_pdf)

    assert isinstance(exc_info.value, PDFIngestionError)
    assert "corrupted.pdf" in str(exc_info.value)


def test_extract_missing_file_raises_invalid_pdf_error(tmp_path: Path) -> None:
    """Missing paths produce InvalidPDFError rather than FileNotFoundError."""
    missing_pdf = tmp_path / "absent.pdf"

    with pytest.raises(InvalidPDFError) as exc_info:
        extract_pdf_pages(missing_pdf)

    assert "absent.pdf" in str(exc_info.value)
    assert "not found" in str(exc_info.value).lower()


def test_extract_zero_page_pdf_raises_invalid_pdf_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PDF reporting zero pages raises InvalidPDFError and closes the document."""
    dummy_pdf = _create_pdf(tmp_path / "zero_pages.pdf", ["placeholder"])

    class ZeroPageDocument:
        needs_pass = False
        is_pdf = True
        page_count = 0
        closed = False

        def close(self) -> None:
            self.closed = True

    fake_doc = ZeroPageDocument()
    monkeypatch.setattr(pymupdf, "open", lambda *args, **kwargs: fake_doc)

    with pytest.raises(InvalidPDFError) as exc_info:
        extract_pdf_pages(dummy_pdf)

    assert "no pages" in str(exc_info.value).lower()
    assert fake_doc.closed is True


def test_extract_pdf_closes_document_on_success_and_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyMuPDF documents are always closed, both on success and when errors occur."""
    valid_pdf = _create_pdf(tmp_path / "close_ok.pdf", ["Resource cleanup test"])
    encrypted_pdf = _create_encrypted_pdf(tmp_path / "close_err.pdf")

    close_calls: list[str] = []
    real_open = pymupdf.open

    class TrackedDocument:
        def __init__(self, inner: pymupdf.Document, label: str) -> None:
            self._inner = inner
            self._label = label

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def close(self) -> None:
            close_calls.append(self._label)
            self._inner.close()

    def tracked_open(filename: Path, *args: Any, **kwargs: Any) -> TrackedDocument:
        doc = real_open(filename, *args, **kwargs)
        return TrackedDocument(doc, Path(filename).name)

    monkeypatch.setattr(pymupdf, "open", tracked_open)

    extract_pdf_pages(valid_pdf)
    with pytest.raises(EncryptedPDFError):
        extract_pdf_pages(encrypted_pdf)

    assert close_calls == ["close_ok.pdf", "close_err.pdf"]


def test_extract_pdf_propagates_unexpected_programming_errors_and_closes_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected internal errors are not swallowed as PDFIngestionError."""
    valid_pdf = _create_pdf(tmp_path / "unexpected_err.pdf", ["Valid text"])
    real_open = pymupdf.open
    closed_flag = {"closed": False}

    class BrokenPageDocument:
        def __init__(self, inner: pymupdf.Document) -> None:
            self._inner = inner

        @property
        def needs_pass(self) -> bool:
            return self._inner.needs_pass

        @property
        def is_pdf(self) -> bool:
            return self._inner.is_pdf

        @property
        def page_count(self) -> int:
            return self._inner.page_count

        def load_page(self, page_index: int) -> Any:
            raise TypeError("Simulated unexpected internal bug")

        def close(self) -> None:
            closed_flag["closed"] = True
            self._inner.close()

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda filename, *args, **kwargs: BrokenPageDocument(
            real_open(filename, *args, **kwargs)
        ),
    )

    with pytest.raises(TypeError, match="Simulated unexpected internal bug"):
        extract_pdf_pages(valid_pdf)

    assert closed_flag["closed"] is True


def test_extracted_page_invariants_and_immutability() -> None:
    """ExtractedPage enforces one-indexed pages, non-empty source, and immutability."""
    page = ExtractedPage(text="Sample", source="doc.pdf", page_number=1)

    with pytest.raises(FrozenInstanceError):
        page.text = "Mutated"  # type: ignore[misc]

    with pytest.raises(ValueError, match="one-indexed"):
        ExtractedPage(text="Sample", source="doc.pdf", page_number=0)

    with pytest.raises(ValueError, match="non-empty"):
        ExtractedPage(text="Sample", source="", page_number=1)
