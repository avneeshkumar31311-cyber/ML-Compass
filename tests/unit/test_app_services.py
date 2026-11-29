"""Unit tests for application-layer PDF upload indexing in src/ml_compass/app_services.py."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pymupdf
import pytest

from src.ml_compass.app_services import (
    DocumentDeletionOutcome,
    FileIndexingOutcome,
    UploadedPDF,
    clear_knowledge_base,
    compute_document_id,
    delete_document_by_id,
    delete_documents_bulk,
    index_pdf_bytes,
    index_uploaded_pdfs,
    sanitize_pdf_filename,
)
from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.embeddings import EmbeddingError
from src.ml_compass.ingestion import (
    EncryptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
)
from src.ml_compass.vector_store import IndexedDocumentInfo, VectorStoreError


def _make_pdf_bytes(
    pages_text: list[str],
    *,
    password: str | None = None,
) -> bytes:
    """Create an in-memory PDF with PyMuPDF."""
    doc = pymupdf.open()
    try:
        for text in pages_text:
            page = doc.new_page()
            if text:
                page.insert_textbox(pymupdf.Rect(50, 50, 545, 750), text, fontsize=12)
        if password is not None:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=password,
            )
        return doc.tobytes()
    finally:
        doc.close()


class _FakeEmbedder:
    """Deterministic fake embedder tracking calls without loading a model."""

    def __init__(self, dim: int = 4, *, fail: bool = False) -> None:
        self.dim = dim
        self.fail = fail
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        if self.fail:
            raise EmbeddingError("Simulated embedding failure")
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i in range(len(texts)):
            vectors[i, i % self.dim] = 1.0
        return vectors


class _FakeVectorStore:
    """In-memory fake ChromaVectorStore tracking documents and failure modes."""

    def __init__(
        self,
        *,
        fail_on_upsert: bool = False,
        fail_on_rollback: bool = False,
    ) -> None:
        self.records: dict[str, TextChunk] = {}
        self.fail_on_upsert = fail_on_upsert
        self.fail_on_rollback = fail_on_rollback
        self.upsert_calls = 0
        self.deleted_document_ids: list[str] = []
        self.deleted_sources: list[str] = []

    def has_document(self, document_id: str) -> bool:
        return any(c.document_id == document_id for c in self.records.values())

    def upsert_chunks(self, chunks: tuple[TextChunk, ...], embeddings: np.ndarray) -> int:
        self.upsert_calls += 1
        if self.fail_on_upsert:
            # Simulate partial write before failing
            if chunks:
                first = chunks[0]
                self.records[f"{first.document_id}::p{first.page_number}::c{first.chunk_index}"] = first
            raise VectorStoreError("Simulated partial upsert failure")
        for chunk in chunks:
            key = f"{chunk.document_id}::p{chunk.page_number}::c{chunk.chunk_index}"
            self.records[key] = chunk
        return len(chunks)

    def delete_by_document_id(self, document_id: str) -> None:
        self.deleted_document_ids.append(document_id)
        if self.fail_on_rollback:
            raise VectorStoreError("Simulated rollback failure")
        to_remove = [k for k, c in self.records.items() if c.document_id == document_id]
        for k in to_remove:
            del self.records[k]

    def delete_by_source(self, source: str) -> None:
        self.deleted_sources.append(source)

    def list_indexed_documents(self) -> tuple[IndexedDocumentInfo, ...]:
        grouped: dict[tuple[str, str | None], int] = {}
        for chunk in self.records.values():
            key = (chunk.source, chunk.document_id)
            grouped[key] = grouped.get(key, 0) + 1
        return tuple(
            IndexedDocumentInfo(
                source=source,
                document_id=doc_id,
                chunk_count=count,
                is_legacy=doc_id is None,
            )
            for (source, doc_id), count in sorted(grouped.items())
        )


# ---------------------------------------------------------------------------
# Filename sanitization & document identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("notes.pdf", "notes.pdf"),
        ("../../etc/notes.pdf", "notes.pdf"),
        ("/tmp/subdir/paper.PDF", "paper.PDF"),
        ("C:\\Users\\alice\\Documents\\lecture.pdf", "lecture.pdf"),
        ("  trimmed.pdf  ", "trimmed.pdf"),
    ],
)
def test_sanitize_pdf_filename_extracts_safe_basename(
    raw_name: str, expected: str
) -> None:
    """Path traversal and Windows/POSIX directories are stripped safely."""
    assert sanitize_pdf_filename(raw_name) == expected


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", ".", "..", "notes.txt", "archive.zip", "no_extension", 123],
)
def test_sanitize_pdf_filename_rejects_invalid_names(bad_name: object) -> None:
    """Invalid, non-PDF, or non-string filenames raise InvalidPDFError."""
    with pytest.raises(InvalidPDFError):
        sanitize_pdf_filename(bad_name)  # type: ignore[arg-type]


def test_compute_document_id_is_deterministic_and_sensitive_to_name_and_bytes() -> None:
    """SHA-256 document IDs distinguish both filename and content changes."""
    pdf_a = _make_pdf_bytes(["Gradient descent minimizes loss."])
    pdf_b = _make_pdf_bytes(["Adam uses adaptive moments."])

    id_1 = compute_document_id("notes.pdf", pdf_a)
    id_2 = compute_document_id("notes.pdf", pdf_a)
    id_diff_bytes = compute_document_id("notes.pdf", pdf_b)
    id_diff_name = compute_document_id("other.pdf", pdf_a)

    assert id_1 == id_2
    assert len(id_1) == 64
    assert id_1 != id_diff_bytes
    assert id_1 != id_diff_name


# ---------------------------------------------------------------------------
# Single-file indexing, validation, provenance & temp cleanup
# ---------------------------------------------------------------------------


def test_index_pdf_bytes_preserves_provenance_and_cleans_temp_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid PDF indexing preserves source, page, chunk index, and document_id."""
    created_dirs: list[Path] = []
    orig_temp_dir = tempfile.TemporaryDirectory

    class _TrackingTempDir(orig_temp_dir):
        def __enter__(self) -> str:
            path = super().__enter__()
            created_dirs.append(Path(path))
            return path

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _TrackingTempDir)

    pdf_bytes = _make_pdf_bytes(["Page one ML content.", "Page two ML content."])
    embedder = _FakeEmbedder()
    store = _FakeVectorStore()

    outcome = index_pdf_bytes(
        UploadedPDF(filename="../../notes.pdf", content=pdf_bytes),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    assert outcome.success is True
    assert outcome.filename == "notes.pdf"
    assert outcome.total_pages == 2
    assert outcome.extracted_pages == 2
    assert outcome.chunk_count == 2
    assert outcome.skipped_duplicate is False
    assert outcome.document_id == compute_document_id("notes.pdf", pdf_bytes)
    assert len(store.records) == 2
    assert store.deleted_sources == []
    assert all(c.source == "notes.pdf" for c in store.records.values())
    assert {c.page_number for c in store.records.values()} == {1, 2}
    assert all(c.chunk_index == 1 for c in store.records.values())
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


@pytest.mark.parametrize(
    ("filename", "content", "expected_exc"),
    [
        ("empty.pdf", b"", InvalidPDFError),
        ("corrupt.pdf", b"not-a-valid-pdf-stream", InvalidPDFError),
        ("encrypted.pdf", _make_pdf_bytes(["Secret"], password="pw"), EncryptedPDFError),
        ("blank.pdf", _make_pdf_bytes([""]), NoExtractableTextError),
    ],
)
def test_index_pdf_bytes_rejects_bad_pdfs_and_cleans_temp_dir(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    content: bytes,
    expected_exc: type[Exception],
) -> None:
    """Invalid, corrupted, encrypted, and textless PDFs fail cleanly without temp leaks."""
    created_dirs: list[Path] = []
    orig_temp_dir = tempfile.TemporaryDirectory

    class _TrackingTempDir(orig_temp_dir):
        def __enter__(self) -> str:
            path = super().__enter__()
            created_dirs.append(Path(path))
            return path

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _TrackingTempDir)

    embedder = _FakeEmbedder()
    store = _FakeVectorStore()

    with pytest.raises(expected_exc):
        index_pdf_bytes(
            UploadedPDF(filename=filename, content=content),
            embedder=embedder,  # type: ignore[arg-type]
            vector_store=store,  # type: ignore[arg-type]
        )

    assert store.upsert_calls == 0
    assert store.records == {}
    for temp_dir in created_dirs:
        assert not temp_dir.exists()


def test_index_pdf_bytes_skips_identical_duplicate_without_embedding_or_upsert() -> None:
    """Uploading the exact same filename and bytes again skips embedding and upsert."""
    pdf_bytes = _make_pdf_bytes(["Backpropagation computes gradients."])
    embedder = _FakeEmbedder()
    store = _FakeVectorStore()

    first = index_pdf_bytes(
        UploadedPDF(filename="notes.pdf", content=pdf_bytes),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )
    second = index_pdf_bytes(
        UploadedPDF(filename="notes.pdf", content=pdf_bytes),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    assert first.skipped_duplicate is False
    assert second.success is True
    assert second.skipped_duplicate is True
    assert second.document_id == first.document_id
    assert len(embedder.calls) == 1
    assert store.upsert_calls == 1
    assert len(store.records) == 1


def test_index_pdf_bytes_keeps_same_filename_with_different_bytes_separate() -> None:
    """Same filename with modified bytes creates a second distinct document version."""
    pdf_v1 = _make_pdf_bytes(["Version 1 content."])
    pdf_v2 = _make_pdf_bytes(["Version 2 content."])
    embedder = _FakeEmbedder()
    store = _FakeVectorStore()

    out_1 = index_pdf_bytes(
        UploadedPDF(filename="notes.pdf", content=pdf_v1),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )
    out_2 = index_pdf_bytes(
        UploadedPDF(filename="notes.pdf", content=pdf_v2),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    assert out_1.document_id != out_2.document_id
    assert len(store.records) == 2
    assert store.deleted_sources == []


# ---------------------------------------------------------------------------
# Batch isolation, progress callbacks, and failure rollback
# ---------------------------------------------------------------------------


def test_index_uploaded_pdfs_isolates_failures_and_reports_progress() -> None:
    """One invalid PDF in a batch does not prevent valid PDFs from indexing."""
    valid_bytes = _make_pdf_bytes(["Support vector machines maximize margin."])
    progress_events: list[tuple[int, int, str]] = []
    embedder = _FakeEmbedder()
    store = _FakeVectorStore()

    outcomes = index_uploaded_pdfs(
        [
            UploadedPDF(filename="bad.txt", content=b"plain text"),
            UploadedPDF(filename="svm.pdf", content=valid_bytes),
            UploadedPDF(filename="empty.pdf", content=b""),
        ],
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
        progress_callback=lambda idx, total, name: progress_events.append(
            (idx, total, name)
        ),
    )

    assert len(outcomes) == 3
    assert outcomes[0].success is False
    assert outcomes[1].success is True
    assert outcomes[1].filename == "svm.pdf"
    assert outcomes[2].success is False
    assert len(store.records) == 1
    assert progress_events == [
        (1, 3, "bad.txt"),
        (2, 3, "svm.pdf"),
        (3, 3, "empty.pdf"),
    ]


def test_existing_documents_intact_when_embedding_fails() -> None:
    """Embedding failure on a new upload leaves existing documents untouched."""
    existing_bytes = _make_pdf_bytes(["Existing document text."])
    new_bytes = _make_pdf_bytes(["New document text."])
    embedder = _FakeEmbedder(fail=False)
    store = _FakeVectorStore()

    index_pdf_bytes(
        UploadedPDF(filename="existing.pdf", content=existing_bytes),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )
    assert len(store.records) == 1

    embedder.fail = True
    outcomes = index_uploaded_pdfs(
        [UploadedPDF(filename="new.pdf", content=new_bytes)],
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    assert outcomes[0].success is False
    assert len(store.records) == 1
    assert next(iter(store.records.values())).source == "existing.pdf"


def test_partial_upsert_failure_rolls_back_only_new_document_id() -> None:
    """Partial upsert failure deletes only the failed new document_id."""
    existing_bytes = _make_pdf_bytes(["Existing doc."])
    new_bytes = _make_pdf_bytes(["New doc."])
    embedder = _FakeEmbedder()
    store = _FakeVectorStore(fail_on_upsert=False)

    existing_out = index_pdf_bytes(
        UploadedPDF(filename="existing.pdf", content=existing_bytes),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )
    store.fail_on_upsert = True
    new_doc_id = compute_document_id("new.pdf", new_bytes)

    outcomes = index_uploaded_pdfs(
        [UploadedPDF(filename="new.pdf", content=new_bytes)],
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    assert outcomes[0].success is False
    assert store.deleted_document_ids == [new_doc_id]
    assert len(store.records) == 1
    assert next(iter(store.records.values())).document_id == existing_out.document_id


def test_rollback_failure_is_reported_without_deleting_other_documents() -> None:
    """If rollback itself fails, the error is surfaced safely and existing docs remain."""
    existing_bytes = _make_pdf_bytes(["Existing doc."])
    new_bytes = _make_pdf_bytes(["New doc."])
    embedder = _FakeEmbedder()
    store = _FakeVectorStore(fail_on_upsert=False, fail_on_rollback=False)

    existing_out = index_pdf_bytes(
        UploadedPDF(filename="existing.pdf", content=existing_bytes),
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    store.fail_on_upsert = True
    store.fail_on_rollback = True
    outcomes = index_uploaded_pdfs(
        [UploadedPDF(filename="new.pdf", content=new_bytes)],
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=store,  # type: ignore[arg-type]
    )

    assert outcomes[0].success is False
    assert "partial upsert failure" in outcomes[0].message.lower()
    assert any(
        c.document_id == existing_out.document_id for c in store.records.values()
    )


# ---------------------------------------------------------------------------
# Knowledge Base deletion & clear helpers
# ---------------------------------------------------------------------------


def test_delete_document_by_id_and_bulk_isolate_failures() -> None:
    """delete_document_by_id and delete_documents_bulk delete by exact ID and report errors."""
    store = _FakeVectorStore()
    doc_a = IndexedDocumentInfo("notes.pdf", "a" * 64, 2, is_legacy=False, page_count=2)
    doc_b = IndexedDocumentInfo("notes.pdf", "b" * 64, 1, is_legacy=False, page_count=1)
    doc_missing = IndexedDocumentInfo("legacy.pdf", None, 1, is_legacy=True)

    store.records["a::p1::c1"] = TextChunk("A1", "notes.pdf", 1, 1, document_id=doc_a.document_id)
    store.records["b::p1::c1"] = TextChunk("B1", "notes.pdf", 1, 1, document_id=doc_b.document_id)

    res_a = delete_document_by_id(doc_a, vector_store=store)  # type: ignore[arg-type]
    assert res_a.success is True
    assert res_a.deleted_chunks == 2
    assert store.deleted_document_ids == ["a" * 64]
    assert list(store.records.keys()) == ["b::p1::c1"]

    res_missing = delete_document_by_id(doc_missing, vector_store=store)  # type: ignore[arg-type]
    assert res_missing.success is False
    assert "missing document id" in res_missing.message.lower()

    store.fail_on_rollback = True
    bulk = delete_documents_bulk([doc_b, doc_missing], vector_store=store)  # type: ignore[arg-type]
    assert len(bulk) == 2
    assert bulk[0].success is False
    assert "failed to delete" in bulk[0].message.lower()
    assert bulk[1].success is False


def test_clear_knowledge_base_handles_success_and_error() -> None:
    """clear_knowledge_base returns deleted count on success and surfaces VectorStoreError."""

    class _ClearableStore:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.cleared = False

        def clear_collection(self) -> int:
            if self.fail:
                raise VectorStoreError("Disk error")
            self.cleared = True
            return 7

    ok, count, msg = clear_knowledge_base(vector_store=_ClearableStore())  # type: ignore[arg-type]
    assert ok is True
    assert count == 7
    assert "7 chunk(s)" in msg

    ok_fail, count_fail, msg_fail = clear_knowledge_base(
        vector_store=_ClearableStore(fail=True)  # type: ignore[arg-type]
    )
    assert ok_fail is False
    assert count_fail == 0
    assert "disk error" in msg_fail.lower()
