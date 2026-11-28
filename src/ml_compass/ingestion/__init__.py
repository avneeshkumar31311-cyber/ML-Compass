"""Public interface for PDF document ingestion in ML Compass."""

from src.ml_compass.ingestion.exceptions import (
    EncryptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
    PDFIngestionError,
)
from src.ml_compass.ingestion.models import ExtractedPage, PDFIngestionResult
from src.ml_compass.ingestion.pdf_loader import extract_pdf_pages
from src.ml_compass.ingestion.pdf_validator import validate_pdf_file

__all__ = [
    "EncryptedPDFError",
    "ExtractedPage",
    "InvalidPDFError",
    "NoExtractableTextError",
    "PDFIngestionError",
    "PDFIngestionResult",
    "extract_pdf_pages",
    "validate_pdf_file",
]
