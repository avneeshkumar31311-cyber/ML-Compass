"""Unit and integration tests for DenseRetriever (src/ml_compass/retrieval/dense_retriever.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.embeddings import InputTooLongError, SentenceTransformerEmbedder
from src.ml_compass.retrieval import (
    DenseRetriever,
    InvalidRetrievalRequestError,
    RetrievalError,
    RetrievedChunk,
)
from src.ml_compass.vector_store import ChromaVectorStore, VectorStoreError


class _FakeModel:
    """Minimal fake SentenceTransformer for offline DenseRetriever tests."""

    def __init__(self, dim: int = 4, max_seq_length: int = 128) -> None:
        self._dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = self
        self.last_query: str | None = None

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

    def encode_query(
        self,
        text: str,
        *,
        show_progress_bar: bool,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        self.last_query = text
        vec = np.zeros(self._dim, dtype=np.float32)
        vec[0] = 1.0
        return vec


def test_dense_retriever_rejects_none_dependencies() -> None:
    """Passing None for embedder or vector_store raises InvalidRetrievalRequestError."""
    fake_embedder = SentenceTransformerEmbedder(model=_FakeModel())
    with pytest.raises(InvalidRetrievalRequestError):
        DenseRetriever(None, fake_embedder)  # type: ignore[arg-type]
    with pytest.raises(InvalidRetrievalRequestError):
        DenseRetriever(fake_embedder, None)  # type: ignore[arg-type]


def test_dense_retriever_validates_query_top_k_and_source(tmp_path: Path) -> None:
    """Invalid query, top_k (including bool), or source raise InvalidRetrievalRequestError."""
    embedder = SentenceTransformerEmbedder(model=_FakeModel())
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma", embedding_dimension=4)
    try:
        retriever = DenseRetriever(embedder, store)

        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("")
        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("   \n")
        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve(None)  # type: ignore[arg-type]

        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("gradient descent", top_k=0)
        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("gradient descent", top_k=-2)
        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("gradient descent", top_k=True)  # type: ignore[arg-type]

        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("gradient descent", source="   ")
    finally:
        store.close()


def test_dense_retriever_returns_empty_tuple_for_empty_store(tmp_path: Path) -> None:
    """Retrieving from an empty store returns an empty tuple."""
    embedder = SentenceTransformerEmbedder(model=_FakeModel())
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma", embedding_dimension=4)
    try:
        retriever = DenseRetriever(embedder, store)
        results = retriever.retrieve("What is backpropagation?")
        assert results == ()
    finally:
        store.close()


def test_dense_retriever_ranking_provenance_and_source_filter(tmp_path: Path) -> None:
    """DenseRetriever preserves Chroma ranking, provenance, scores, and source filtering."""
    fake_model = _FakeModel(dim=4)
    embedder = SentenceTransformerEmbedder(model=fake_model)
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma", embedding_dimension=4)
    try:
        c1 = TextChunk(text="Exact match.", source="ml.pdf", page_number=1, chunk_index=1)
        c2 = TextChunk(text="Close match.", source="ml.pdf", page_number=3, chunk_index=2)
        c3 = TextChunk(text="Other doc.", source="dl.pdf", page_number=2, chunk_index=1)

        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
        v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        store.upsert_chunks([c1, c2, c3], np.vstack([v1, v2, v3]))

        retriever = DenseRetriever(embedder, store)
        results = retriever.retrieve("gradient descent", top_k=2)

        assert isinstance(results, tuple)
        assert len(results) == 2
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert [r.rank for r in results] == [1, 2]
        assert results[0].chunk == c1
        assert results[1].chunk == c2
        assert results[0].distance <= results[1].distance
        assert results[0].similarity_score == pytest.approx(1.0 - results[0].distance)
        assert results[1].similarity_score == pytest.approx(1.0 - results[1].distance)

        filtered = retriever.retrieve("gradient descent", top_k=5, source="dl.pdf")
        assert len(filtered) == 1
        assert filtered[0].rank == 1
        assert filtered[0].chunk == c3
    finally:
        store.close()


def test_dense_retriever_propagates_embedding_and_store_errors(tmp_path: Path) -> None:
    """EmbeddingError and VectorStoreError subclasses propagate unmodified."""
    embedder = SentenceTransformerEmbedder(model=_FakeModel(dim=4, max_seq_length=5))
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma", embedding_dimension=4)
    retriever = DenseRetriever(embedder, store)

    # Oversized query raises InputTooLongError from embedder.
    with pytest.raises(InputTooLongError):
        retriever.retrieve("one two three four five six")

    # Closed store raises VectorStoreError.
    store.close()
    with pytest.raises(VectorStoreError):
        retriever.retrieve("valid query")


def test_retrieval_exception_hierarchy() -> None:
    """InvalidRetrievalRequestError inherits from RetrievalError."""
    assert issubclass(InvalidRetrievalRequestError, RetrievalError)


# ---------------------------------------------------------------------------
# Additional validation & dependency-forwarding spy tests
# ---------------------------------------------------------------------------


class _SpyEmbedder:
    """Tracking fake embedder recording every embed_query call."""

    def __init__(self, vector: np.ndarray | None = None) -> None:
        self.calls: list[str] = []
        self._vector = (
            vector
            if vector is not None
            else np.array([0.25, 0.5, 0.75, 0.1], dtype=np.float32)
        )

    def embed_query(self, text: str) -> np.ndarray:
        self.calls.append(text)
        return self._vector


class _SpyVectorStore:
    """Tracking fake vector store recording every search call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query_embedding: Any,
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> tuple[Any, ...]:
        self.calls.append(
            {
                "query_embedding": query_embedding,
                "top_k": top_k,
                "where": where,
            }
        )
        return ()


@pytest.mark.parametrize("bad_top_k", [1.5, "5", None])
def test_dense_retriever_rejects_non_int_top_k_without_calling_dependencies(
    bad_top_k: object,
) -> None:
    """Rejects top_k values 1.5, '5', and None without invoking embedder or store."""
    spy_embedder = _SpyEmbedder()
    spy_store = _SpyVectorStore()
    retriever = DenseRetriever(spy_embedder, spy_store)  # type: ignore[arg-type]

    with pytest.raises(InvalidRetrievalRequestError):
        retriever.retrieve("What is backpropagation?", top_k=bad_top_k)  # type: ignore[arg-type]

    assert spy_embedder.calls == []
    assert spy_store.calls == []


@pytest.mark.parametrize("bad_source", [123, [], ""])
def test_dense_retriever_rejects_invalid_source_without_calling_dependencies(
    bad_source: object,
) -> None:
    """Rejects source values 123, [], and '' without invoking embedder or store."""
    spy_embedder = _SpyEmbedder()
    spy_store = _SpyVectorStore()
    retriever = DenseRetriever(spy_embedder, spy_store)  # type: ignore[arg-type]

    with pytest.raises(InvalidRetrievalRequestError):
        retriever.retrieve("What is backpropagation?", source=bad_source)  # type: ignore[arg-type]

    assert spy_embedder.calls == []
    assert spy_store.calls == []


def test_dense_retriever_rejects_invalid_query_without_calling_dependencies() -> None:
    """Invalid query does not invoke embedder or vector_store."""
    spy_embedder = _SpyEmbedder()
    spy_store = _SpyVectorStore()
    retriever = DenseRetriever(spy_embedder, spy_store)  # type: ignore[arg-type]

    with pytest.raises(InvalidRetrievalRequestError):
        retriever.retrieve("   ")

    assert spy_embedder.calls == []
    assert spy_store.calls == []


def test_dense_retriever_forwards_exact_query_vector_top_k_and_source_filter() -> None:
    """Original query, single embed_query call, vector, top_k, and source filter are forwarded."""
    expected_vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    spy_embedder = _SpyEmbedder(vector=expected_vec)
    spy_store = _SpyVectorStore()
    retriever = DenseRetriever(spy_embedder, spy_store)  # type: ignore[arg-type]

    raw_query = "  What is Gradient Descent?  "
    retriever.retrieve(raw_query, top_k=7, source="notes.pdf")

    assert spy_embedder.calls == [raw_query]
    assert len(spy_store.calls) == 1
    assert spy_store.calls[0]["query_embedding"] is expected_vec
    assert spy_store.calls[0]["top_k"] == 7
    assert spy_store.calls[0]["where"] == {"source": "notes.pdf"}


def test_dense_retriever_passes_where_none_when_source_omitted() -> None:
    """Omitting source forwards where=None to vector_store.search()."""
    expected_vec = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
    spy_embedder = _SpyEmbedder(vector=expected_vec)
    spy_store = _SpyVectorStore()
    retriever = DenseRetriever(spy_embedder, spy_store)  # type: ignore[arg-type]

    retriever.retrieve("Explain dropout", top_k=3)

    assert len(spy_embedder.calls) == 1
    assert len(spy_store.calls) == 1
    assert spy_store.calls[0]["query_embedding"] is expected_vec
    assert spy_store.calls[0]["top_k"] == 3
    assert spy_store.calls[0]["where"] is None
