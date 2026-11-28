"""Validation helpers for PDF input files."""

from pathlib import Path

from src.ml_compass.ingestion.exceptions import InvalidPDFError


def validate_pdf_file(file_path: str | Path) -> Path:
    """Validate that a given path points to a readable, non-empty PDF file.

    Args:
        file_path: Filesystem path to the candidate PDF file. User home
            notation (``~``) is expanded before validation.

    Returns:
        The validated ``Path`` object.

    Raises:
        InvalidPDFError: If the path is invalid, missing, not a regular file,
            does not have a ``.pdf`` extension, or is zero bytes.
    """
    if not isinstance(file_path, (str, Path)):
        raise InvalidPDFError("Invalid file path provided. Expected a path string or Path.")

    if isinstance(file_path, str) and not file_path.strip():
        raise InvalidPDFError("No PDF file path was provided.")

    candidate = Path(file_path).expanduser()
    display_name = candidate.name or str(candidate)

    if not candidate.exists():
        raise InvalidPDFError(f"The PDF file '{display_name}' was not found.")

    if not candidate.is_file():
        raise InvalidPDFError(f"The path '{display_name}' is not a regular file.")

    if candidate.suffix.lower() != ".pdf":
        raise InvalidPDFError(
            f"Unsupported file type for '{display_name}'. Only .pdf files are supported."
        )

    if candidate.stat().st_size == 0:
        raise InvalidPDFError(f"The PDF file '{display_name}' is empty (0 bytes).")

    return candidate
