"""Custom exception hierarchy for PDF document ingestion."""


class PDFIngestionError(Exception):
    """Base exception for errors encountered during PDF ingestion."""


class InvalidPDFError(PDFIngestionError):
    """Raised when a file is missing, unsupported, empty, or not a valid PDF."""


class EncryptedPDFError(PDFIngestionError):
    """Raised when a PDF is password-protected and cannot be read."""


class NoExtractableTextError(PDFIngestionError):
    """Raised when a PDF contains no extractable text across any of its pages."""
