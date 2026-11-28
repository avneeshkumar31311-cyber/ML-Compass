"""Unit and integration tests for ChromaVectorStore backed by tmp_path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.vector_store import (
    ChromaVectorStore,
    CollectionCompatibilityError,
    InvalidVectorError,
    VectorSearchResult,
    VectorStoreError,
)


def _unit_vec(dim: int, index: int) -> np.ndarray:
    """Create a deterministic normalized float32 unit vector."""
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _make_store(
    tmp_path: Path,
    *,
    subdir: str = "chroma_db",
    collection_name: str = "test_chunks",
    model_name: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    dim: int = 4,
) -> ChromaVectorStore:
    return ChromaVectorStore(
        persist_directory=tmp_path / subdir,
        collection_name=collection_name,
        embedding_model_name=model_name,
        embedding_dimension=dim,
    )


# ---------------------------------------------------------------------------
# Initialization & compatibility
# ---------------------------------------------------------------------------


def test_store_creates_persist_directory_and_collection_metadata(tmp_path: Path) -> None:
    """Initialization creates persist directory, cosine space, and collection metadata."""
    persist_dir = tmp_path / "nested" / "chroma"
    assert not persist_dir.exists()

    store = ChromaVectorStore(
        persist_directory=persist_dir,
        embedding_dimension=4,
    )
    try:
        assert persist_dir.is_dir()
        assert store.count() == 0
        assert store._collection.name == "ml_compass_chunks"
        meta = store._collection.metadata
        assert meta["hnsw:space"] == "cosine"
        assert meta["embedding_model_name"] == "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
        assert int(meta["embedding_dimension"]) == 4
    finally:
        store.close()


def test_store_reopening_compatible_collection_succeeds(tmp_path: Path) -> None:
    """Reopening an existing collection with matching metadata succeeds."""
    store1 = _make_store(tmp_path, dim=4)
    store1.close()

    store2 = _make_store(tmp_path, dim=4)
    try:
        assert store2.count() == 0
    finally:
        store2.close()


def test_store_reopening_with_model_mismatch_raises(tmp_path: Path) -> None:
    """Reopening an existing collection with a different model name raises."""
    store1 = _make_store(tmp_path, model_name="model-a", dim=4)
    store1.close()

    with pytest.raises(CollectionCompatibilityError, match="incompatible"):
        _make_store(tmp_path, model_name="model-b", dim=4)


def test_store_reopening_with_dimension_mismatch_raises(tmp_path: Path) -> None:
    """Reopening an existing collection with a different dimension raises."""
    store1 = _make_store(tmp_path, dim=4)
    store1.close()

    with pytest.raises(CollectionCompatibilityError, match="incompatible"):
        _make_store(tmp_path, dim=8)


def test_store_invalid_constructor_args_raise(tmp_path: Path) -> None:
    """Empty collection/model names or non-positive dimensions raise VectorStoreError."""
    with pytest.raises(VectorStoreError):
        _make_store(tmp_path, collection_name="  ")
    with pytest.raises(VectorStoreError):
        _make_store(tmp_path, model_name="")
    with pytest.raises(VectorStoreError):
        _make_store(tmp_path, dim=0)


# ---------------------------------------------------------------------------
# Upsert behavior
# ---------------------------------------------------------------------------


def test_upsert_chunks_stores_documents_metadata_and_deterministic_ids(
    tmp_path: Path,
) -> None:
    """Upserting chunks stores text, metadata, and deterministic IDs without duplicates."""
    store = _make_store(tmp_path, dim=4)
    try:
        chunks = [
            TextChunk(text="Gradient descent minimizes loss.", source="ml.pdf", page_number=1, chunk_index=1),
            TextChunk(text="Backpropagation computes gradients.", source="ml.pdf", page_number=2, chunk_index=1),
        ]
        vectors = np.vstack([_unit_vec(4, 0), _unit_vec(4, 1)])

        inserted = store.upsert_chunks(chunks, vectors)
        assert inserted == 2
        assert store.count() == 2

        # Repeated upsert updates without creating duplicates.
        inserted_again = store.upsert_chunks(chunks, vectors)
        assert inserted_again == 2
        assert store.count() == 2

        raw = store._collection.get(include=["documents", "metadatas"])
        assert set(raw["ids"]) == {"ml.pdf::p1::c1", "ml.pdf::p2::c1"}
        assert "Gradient descent minimizes loss." in raw["documents"]
        assert {"source": "ml.pdf", "page_number": 1, "chunk_index": 1} in raw["metadatas"]
    finally:
        store.close()


def test_upsert_empty_chunks_returns_zero_and_rejects_mismatched_vectors(
    tmp_path: Path,
) -> None:
    """Empty chunks + empty embeddings return 0; non-empty embeddings raise."""
    store = _make_store(tmp_path, dim=4)
    try:
        assert store.upsert_chunks([], np.empty((0, 4), dtype=np.float32)) == 0
        with pytest.raises(InvalidVectorError):
            store.upsert_chunks([], _unit_vec(4, 0)[None, :])
    finally:
        store.close()


def test_upsert_rejects_count_mismatch_wrong_dim_nan_and_inf(tmp_path: Path) -> None:
    """Count mismatches, wrong dimensions, NaN, and Inf raise InvalidVectorError."""
    store = _make_store(tmp_path, dim=4)
    try:
        chunk = TextChunk(text="Test chunk", source="a.pdf", page_number=1, chunk_index=1)

        with pytest.raises(InvalidVectorError):
            store.upsert_chunks([chunk], np.vstack([_unit_vec(4, 0), _unit_vec(4, 1)]))
        with pytest.raises(InvalidVectorError):
            store.upsert_chunks([chunk], np.ones((1, 3), dtype=np.float32))

        nan_vec = _unit_vec(4, 0)[None, :].copy()
        nan_vec[0, 1] = np.nan
        with pytest.raises(InvalidVectorError):
            store.upsert_chunks([chunk], nan_vec)

        inf_vec = _unit_vec(4, 0)[None, :].copy()
        inf_vec[0, 2] = np.inf
        with pytest.raises(InvalidVectorError):
            store.upsert_chunks([chunk], inf_vec)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Similarity search
# ---------------------------------------------------------------------------


def test_search_empty_collection_returns_empty_tuple(tmp_path: Path) -> None:
    """Searching an empty collection returns an empty tuple."""
    store = _make_store(tmp_path, dim=4)
    try:
        results = store.search(_unit_vec(4, 0), top_k=5)
        assert results == ()
    finally:
        store.close()


def test_search_returns_ordered_results_with_top_k_and_where_filter(
    tmp_path: Path,
) -> None:
    """Search returns results ordered by ascending cosine distance and supports filtering."""
    store = _make_store(tmp_path, dim=4)
    try:
        c1 = TextChunk(text="Exact match chunk.", source="doc1.pdf", page_number=1, chunk_index=1)
        c2 = TextChunk(text="Close match chunk.", source="doc1.pdf", page_number=2, chunk_index=1)
        c3 = TextChunk(text="Orthogonal chunk.", source="doc2.pdf", page_number=1, chunk_index=1)

        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
        v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        store.upsert_chunks([c1, c2, c3], np.vstack([v1, v2, v3]))

        # top_k larger than collection count returns all 3 in ascending distance order.
        results = store.search(v1, top_k=10)
        assert len(results) == 3
        assert all(isinstance(r, VectorSearchResult) for r in results)
        assert results[0].chunk == c1
        assert results[1].chunk == c2
        assert results[2].chunk == c3
        assert results[0].distance <= results[1].distance <= results[2].distance

        # top_k=1 limits results.
        top1 = store.search(v1, top_k=1)
        assert len(top1) == 1
        assert top1[0].chunk == c1

        # Metadata filtering with where={"source": "doc2.pdf"}.
        filtered = store.search(v1, top_k=5, where={"source": "doc2.pdf"})
        assert len(filtered) == 1
        assert filtered[0].chunk == c3
    finally:
        store.close()


def test_search_validation_errors(tmp_path: Path) -> None:
    """Invalid top_k, query dimensions, NaN, and Inf raise expected errors."""
    store = _make_store(tmp_path, dim=4)
    try:
        with pytest.raises(VectorStoreError):
            store.search(_unit_vec(4, 0), top_k=0)
        with pytest.raises(InvalidVectorError):
            store.search(np.ones(3, dtype=np.float32), top_k=2)

        nan_q = _unit_vec(4, 0).copy()
        nan_q[0] = np.nan
        with pytest.raises(InvalidVectorError):
            store.search(nan_q, top_k=2)

        inf_q = _unit_vec(4, 0).copy()
        inf_q[0] = np.inf
        with pytest.raises(InvalidVectorError):
            store.search(inf_q, top_k=2)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Delete, close, and persistence integration
# ---------------------------------------------------------------------------


def test_delete_by_source_removes_only_matching_source(tmp_path: Path) -> None:
    """delete_by_source removes only chunks belonging to the exact source filename."""
    store = _make_store(tmp_path, dim=4)
    try:
        c1 = TextChunk(text="Keep this.", source="keep.pdf", page_number=1, chunk_index=1)
        c2 = TextChunk(text="Delete this.", source="remove.pdf", page_number=1, chunk_index=1)
        store.upsert_chunks([c1, c2], np.vstack([_unit_vec(4, 0), _unit_vec(4, 1)]))
        assert store.count() == 2

        store.delete_by_source("remove.pdf")
        assert store.count() == 1
        hits = store.search(_unit_vec(4, 0), top_k=5)
        assert len(hits) == 1
        assert hits[0].chunk == c1
    finally:
        store.close()


def test_integration_chunk_persistence_across_close_and_reopen(tmp_path: Path) -> None:
    """Integration: insert TextChunks with deterministic vectors, search, close, reopen, verify."""
    chunks = [
        TextChunk(
            text="Gradient Descent updates parameters iteratively.",
            source="optimization.pdf",
            page_number=3,
            chunk_index=1,
        ),
        TextChunk(
            text="Cross-entropy measures classification loss.",
            source="losses.pdf",
            page_number=5,
            chunk_index=2,
        ),
    ]
    vectors = np.vstack([_unit_vec(4, 0), _unit_vec(4, 2)])

    store = _make_store(tmp_path, subdir="persistent_chroma", dim=4)
    assert store.upsert_chunks(chunks, vectors) == 2
    initial_hits = store.search(_unit_vec(4, 0), top_k=1)
    assert len(initial_hits) == 1
    assert initial_hits[0].chunk == chunks[0]
    store.close()

    # Reopen from the same tmp_path directory and verify data persisted.
    reopened = _make_store(tmp_path, subdir="persistent_chroma", dim=4)
    try:
        assert reopened.count() == 2
        persisted_hits = reopened.search(_unit_vec(4, 2), top_k=1)
        assert len(persisted_hits) == 1
        hit = persisted_hits[0]
        assert hit.id == "losses.pdf::p5::c2"
        assert hit.chunk.text == "Cross-entropy measures classification loss."
        assert hit.chunk.source == "losses.pdf"
        assert hit.chunk.page_number == 5
        assert hit.chunk.chunk_index == 2
    finally:
        reopened.close()
