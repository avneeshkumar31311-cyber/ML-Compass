"""Application-layer PDF upload indexing helpers for ML Compass."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile

from src.ml_compass.chunking import chunk_pages
from src.ml_compass.embeddings import EmbeddingError, SentenceTransformerEmbedder
from src.ml_compass.ingestion import (
    InvalidPDFError,
    PDFIngestionError,
    extract_pdf_pages,
    validate_pdf_file,
)
from src.ml_compass.vector_store import (
    ChromaVectorStore,
    IndexedDocumentInfo,
    VectorStoreError,
)


@dataclass(frozen=True, slots=True)
class DocumentDeletionOutcome:
    """Outcome of deleting a single indexed document by document_id."""

    document_id: str
    filename: str
    success: bool
    deleted_chunks: int = 0
    message: str = ""


@dataclass(frozen=True, slots=True)
class UploadedPDF:
    """In-memory representation of an uploaded PDF file."""

    filename: str
    content: bytes


@dataclass(frozen=True, slots=True)
class FileIndexingOutcome:
    """Per-file outcome returned after indexing an uploaded PDF."""

    filename: str
    success: bool
    document_id: str | None = None
    total_pages: int = 0
    extracted_pages: int = 0
    chunk_count: int = 0
    skipped_duplicate: bool = False
    message: str = ""


def sanitize_pdf_filename(raw_name: str) -> str:
    """Extract a safe PDF basename without trusting client path components."""
    if not isinstance(raw_name, str):
        raise InvalidPDFError("Uploaded filename must be a string.")

    normalized = raw_name.replace("\\", "/").strip()
    basename = normalized.split("/")[-1].strip()
    if not basename or basename in {".", ".."}:
        raise InvalidPDFError("Uploaded file has an invalid filename.")
    if Path(basename).suffix.lower() != ".pdf":
        raise InvalidPDFError(
            f"Unsupported file '{basename}'. Please upload a .pdf document."
        )
    return basename


def compute_document_id(filename: str, content: bytes) -> str:
    """Compute a stable SHA-256 document ID from sanitized filename and PDF bytes."""
    hasher = hashlib.sha256()
    hasher.update(filename.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(content)
    return hasher.hexdigest()


def index_pdf_bytes(
    uploaded_pdf: UploadedPDF,
    *,
    embedder: SentenceTransformerEmbedder,
    vector_store: ChromaVectorStore,
) -> FileIndexingOutcome:
    """Validate, extract, chunk, embed, and safely index one uploaded PDF."""
    safe_name = sanitize_pdf_filename(uploaded_pdf.filename)

    if not isinstance(uploaded_pdf.content, (bytes, bytearray)) or not uploaded_pdf.content:
        raise InvalidPDFError(
            f"The uploaded PDF '{safe_name}' is empty (0 bytes)."
        )

    raw_bytes = bytes(uploaded_pdf.content)
    document_id = compute_document_id(safe_name, raw_bytes)

    if vector_store.has_document(document_id):
        return FileIndexingOutcome(
            filename=safe_name,
            success=True,
            document_id=document_id,
            skipped_duplicate=True,
            message=(
                f"Already indexed (ID {document_id[:8]}); skipped redundant indexing."
            ),
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_path = Path(tmp_dir) / safe_name
        temp_path.write_bytes(raw_bytes)

        validate_pdf_file(temp_path)
        ingestion_result = extract_pdf_pages(temp_path)

    chunks = chunk_pages(
        ingestion_result.pages,
        document_id=document_id,
    )
    if not chunks:
        raise InvalidPDFError(
            f"No text chunks could be created from '{ingestion_result.source}'."
        )

    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])

    try:
        upserted_count = vector_store.upsert_chunks(chunks, embeddings)
    except Exception:
        # Roll back only the newly attempted document_id if upsert partially wrote.
        try:
            vector_store.delete_by_document_id(document_id)
        except Exception:
            pass
        raise

    skipped_note = (
        f" ({len(ingestion_result.skipped_page_numbers)} empty page(s) skipped)"
        if ingestion_result.skipped_page_numbers
        else ""
    )

    return FileIndexingOutcome(
        filename=ingestion_result.source,
        success=True,
        document_id=document_id,
        total_pages=ingestion_result.total_pages,
        extracted_pages=len(ingestion_result.pages),
        chunk_count=upserted_count,
        skipped_duplicate=False,
        message=(
            f"Indexed {upserted_count} chunk(s) from "
            f"{len(ingestion_result.pages)}/{ingestion_result.total_pages} page(s) "
            f"(ID {document_id[:8]}){skipped_note}."
        ),
    )


def index_uploaded_pdfs(
    uploaded_pdfs: Sequence[UploadedPDF],
    *,
    embedder: SentenceTransformerEmbedder,
    vector_store: ChromaVectorStore,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[FileIndexingOutcome, ...]:
    """Process a batch of uploaded PDFs independently with per-file error isolation."""
    outcomes: list[FileIndexingOutcome] = []
    total = len(uploaded_pdfs)

    for index, uploaded_pdf in enumerate(uploaded_pdfs, start=1):
        display_name = uploaded_pdf.filename or f"document_{index}.pdf"
        if progress_callback is not None:
            progress_callback(index, total, display_name)

        try:
            outcome = index_pdf_bytes(
                uploaded_pdf,
                embedder=embedder,
                vector_store=vector_store,
            )
        except (PDFIngestionError, EmbeddingError, VectorStoreError, ValueError) as exc:
            outcomes.append(
                FileIndexingOutcome(
                    filename=display_name,
                    success=False,
                    message=str(exc),
                )
            )
        except Exception:
            outcomes.append(
                FileIndexingOutcome(
                    filename=display_name,
                    success=False,
                    message=(
                        f"Unexpected error while indexing '{display_name}'. "
                        "Please verify the PDF file and try again."
                    ),
                )
            )
        else:
            outcomes.append(outcome)

    return tuple(outcomes)


def delete_document_by_id(
    doc: IndexedDocumentInfo,
    *,
    vector_store: ChromaVectorStore,
) -> DocumentDeletionOutcome:
    """Delete a single indexed document strictly by its document_id."""
    if not doc.document_id or not doc.document_id.strip():
        return DocumentDeletionOutcome(
            document_id="",
            filename=doc.source,
            success=False,
            message=f"Cannot delete '{doc.source}': missing document ID.",
        )

    short_id = (
        "legacy"
        if doc.is_legacy and doc.document_id.startswith("legacy:")
        else doc.document_id[:8]
    )
    try:
        vector_store.delete_by_document_id(doc.document_id)
    except VectorStoreError as exc:
        return DocumentDeletionOutcome(
            document_id=doc.document_id,
            filename=doc.source,
            success=False,
            message=f"Failed to delete '{doc.source}' ({short_id}): {exc}",
        )
    except Exception:
        return DocumentDeletionOutcome(
            document_id=doc.document_id,
            filename=doc.source,
            success=False,
            message=f"Unexpected error while deleting '{doc.source}' ({short_id}).",
        )

    return DocumentDeletionOutcome(
        document_id=doc.document_id,
        filename=doc.source,
        success=True,
        deleted_chunks=doc.chunk_count,
        message=(
            f"Deleted '{doc.source}' ({short_id}, {doc.chunk_count} chunk(s))."
        ),
    )


def delete_documents_bulk(
    docs: Sequence[IndexedDocumentInfo],
    *,
    vector_store: ChromaVectorStore,
) -> tuple[DocumentDeletionOutcome, ...]:
    """Delete multiple selected documents independently by document_id."""
    return tuple(
        delete_document_by_id(doc, vector_store=vector_store) for doc in docs
    )


def clear_knowledge_base(
    *,
    vector_store: ChromaVectorStore,
) -> tuple[bool, int, str]:
    """Clear all indexed documents while preserving the ChromaDB collection."""
    try:
        deleted_chunks = vector_store.clear_collection()
    except VectorStoreError as exc:
        return False, 0, f"Failed to clear Knowledge Base: {exc}"
    except Exception:
        return False, 0, "Unexpected error while clearing Knowledge Base."

    return True, deleted_chunks, f"Cleared Knowledge Base ({deleted_chunks} chunk(s) removed)."
