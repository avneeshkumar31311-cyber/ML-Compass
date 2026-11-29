"""Real ChromaDB integration tests for document identity, discovery, and legacy migration."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.vector_store import (
    ChromaVectorStore,
    IndexedDocumentInfo,
    VectorStoreError,
)


def _unit_vec(dim: int, index: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _make_store(tmp_path: Path, *, name: str = "test_identity") -> ChromaVectorStore:
    return ChromaVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name=name,
        embedding_dimension=4,
    )


def test_same_filename_different_document_ids_coexist_and_do_not_collide(
    tmp_path: Path,
) -> None:
    """Two document versions sharing a filename coexist with distinct chunk IDs."""
    store = _make_store(tmp_path)
    try:
        doc_v1 = "a" * 64
        doc_v2 = "b" * 64
        chunks_v1 = [
            TextChunk("V1 page 1 text", "notes.pdf", 1, 1, document_id=doc_v1),
            TextChunk("V1 page 2 text", "notes.pdf", 2, 1, document_id=doc_v1),
        ]
        chunks_v2 = [
            TextChunk("V2 page 1 text", "notes.pdf", 1, 1, document_id=doc_v2),
        ]

        store.upsert_chunks(chunks_v1, np.stack([_unit_vec(4, 0), _unit_vec(4, 1)]))
        store.upsert_chunks(chunks_v2, np.stack([_unit_vec(4, 2)]))

        assert store.count() == 3
        assert store.has_document(doc_v1) is True
        assert store.has_document(doc_v2) is True
        assert store.has_document("c" * 64) is False

        # Repeated upsert is idempotent
        store.upsert_chunks(chunks_v2, np.stack([_unit_vec(4, 2)]))
        assert store.count() == 3

        listed = store.list_indexed_documents()
        assert len(listed) == 2
        assert sum(d.chunk_count for d in listed) == store.count()
        assert listed == (
            IndexedDocumentInfo("notes.pdf", doc_v1, 2, is_legacy=False),
            IndexedDocumentInfo("notes.pdf", doc_v2, 1, is_legacy=False),
        )

        # Delete only v1; v2 remains intact
        store.delete_by_document_id(doc_v1)
        assert store.has_document(doc_v1) is False
        assert store.has_document(doc_v2) is True
        assert store.count() == 1
        assert store.list_indexed_documents() == (
            IndexedDocumentInfo("notes.pdf", doc_v2, 1, is_legacy=False),
        )
    finally:
        store.close()


def test_legacy_migration_preserves_records_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """Legacy records without document_id are migrated in-place without re-embedding."""
    store = _make_store(tmp_path)
    try:
        legacy_vec = _unit_vec(4, 0)
        legacy_chunk = TextChunk(
            text="Legacy gradient descent notes.",
            source="notes.pdf",
            page_number=2,
            chunk_index=3,
            document_id=None,
        )
        store.upsert_chunks([legacy_chunk], np.stack([legacy_vec]))

        # Confirm raw record initially has no document_id in metadata
        before = store._collection.get(include=["documents", "metadatas", "embeddings"])
        assert before["ids"] == ["notes.pdf::p2::c3"]
        assert "document_id" not in before["metadatas"][0]

        migrated_first = store.migrate_legacy_documents()
        assert migrated_first == 1

        expected_legacy_id = (
            f"legacy:{hashlib.sha256('notes.pdf'.encode('utf-8')).hexdigest()}"
        )
        after = store._collection.get(include=["documents", "metadatas", "embeddings"])
        assert after["ids"] == ["notes.pdf::p2::c3"]
        assert after["documents"] == ["Legacy gradient descent notes."]
        np.testing.assert_allclose(after["embeddings"][0], legacy_vec, atol=1e-6)
        assert after["metadatas"][0]["source"] == "notes.pdf"
        assert after["metadatas"][0]["page_number"] == 2
        assert after["metadatas"][0]["chunk_index"] == 3
        assert after["metadatas"][0]["document_id"] == expected_legacy_id
        assert after["metadatas"][0]["is_legacy"] is True

        # Second migration is a no-op
        migrated_second = store.migrate_legacy_documents()
        assert migrated_second == 0

        # Coexist with modern document sharing the same filename
        modern_id = "d" * 64
        modern_chunk = TextChunk(
            text="Modern notes version.",
            source="notes.pdf",
            page_number=1,
            chunk_index=1,
            document_id=modern_id,
        )
        store.upsert_chunks([modern_chunk], np.stack([_unit_vec(4, 1)]))

        listed = store.list_indexed_documents()
        assert sum(d.chunk_count for d in listed) == store.count() == 2
        assert {d.document_id for d in listed} == {expected_legacy_id, modern_id}
        legacy_entry = next(d for d in listed if d.is_legacy)
        modern_entry = next(d for d in listed if not d.is_legacy)
        assert legacy_entry.document_id == expected_legacy_id
        assert modern_entry.document_id == modern_id
    finally:
        store.close()


def test_failed_legacy_migration_can_be_safely_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If collection.update fails mid-migration, retrying completes cleanly."""
    store = _make_store(tmp_path)
    try:
        legacy_chunk = TextChunk("Legacy text", "notes.pdf", 1, 1, document_id=None)
        store.upsert_chunks([legacy_chunk], np.stack([_unit_vec(4, 0)]))

        orig_update = store._collection.update

        def _failing_update(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("Simulated transient update failure")

        monkeypatch.setattr(store._collection, "update", _failing_update)
        with pytest.raises(VectorStoreError):
            store.migrate_legacy_documents()

        # Retry succeeds after restoring update
        monkeypatch.setattr(store._collection, "update", orig_update)
        assert store.migrate_legacy_documents() == 1
        assert store.migrate_legacy_documents() == 0
    finally:
        store.close()


def test_list_indexed_documents_skips_redundant_migration_scans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated list_indexed_documents calls skip migrate_legacy_documents until new legacy data arrives."""
    store = _make_store(tmp_path)
    try:
        modern_chunk = TextChunk("Modern text", "notes.pdf", 1, 1, document_id="e" * 64)
        store.upsert_chunks([modern_chunk], np.stack([_unit_vec(4, 0)]))

        migration_calls = 0
        orig_migrate = store.migrate_legacy_documents

        def _spy_migrate() -> int:
            nonlocal migration_calls
            migration_calls += 1
            return orig_migrate()

        monkeypatch.setattr(store, "migrate_legacy_documents", _spy_migrate)

        store.list_indexed_documents()
        store.list_indexed_documents()
        store.list_indexed_documents()
        assert migration_calls == 1

        # Upserting a new legacy chunk resets the flag so it is migrated on next listing
        legacy_chunk = TextChunk("Legacy text", "old.pdf", 1, 1, document_id=None)
        store.upsert_chunks([legacy_chunk], np.stack([_unit_vec(4, 1)]))
        listed = store.list_indexed_documents()
        assert migration_calls == 2
        assert any(d.source == "old.pdf" and d.is_legacy for d in listed)
    finally:
        store.close()
