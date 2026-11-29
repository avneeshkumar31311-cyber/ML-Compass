"""Tests for document_id filtering in DenseRetriever and GroundedRAGService."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.embeddings import SentenceTransformerEmbedder
from src.ml_compass.generation import (
    GroundedRAGService,
    LLMGenerationError,
    MissingConfigurationError,
)
from src.ml_compass.generation.gemini_generator import GeminiAnswerGenerator
from src.ml_compass.retrieval import DenseRetriever, InvalidRetrievalRequestError
from src.ml_compass.vector_store import ChromaVectorStore


class _FakeModel:
    """Offline deterministic 4-D embedding model."""

    def __init__(self) -> None:
        self._dim = 4
        self.max_seq_length = 128
        self.tokenizer = self

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split()) + 2))

    def encode_query(
        self,
        text: str,
        *,
        show_progress_bar: bool,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        vec[0] = 1.0
        return vec


class _FakeGeminiClient:
    """Offline fake google.genai client."""

    def __init__(self, response_text: str = "Gradient descent updates weights [S1].", error: Exception | None = None) -> None:
        self.response_text = response_text
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error

        class _Resp:
            def __init__(self, text: str) -> None:
                self.text = text

        return _Resp(self.response_text)

    def close(self) -> None:
        pass


def _unit_vec(index: int) -> np.ndarray:
    vec = np.zeros(4, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _seed_store(tmp_path: Path) -> tuple[ChromaVectorStore, str, str, str]:
    """Create a real ChromaVectorStore with legacy + two modern same-name docs."""
    store = ChromaVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="retrieval_doc_filter",
        embedding_dimension=4,
    )
    doc_v1 = "1" * 64
    doc_v2 = "2" * 64

    chunks = [
        TextChunk("Legacy notes content.", "notes.pdf", 1, 1, document_id=None),
        TextChunk("Modern v1 notes content.", "notes.pdf", 2, 1, document_id=doc_v1),
        TextChunk("Modern v2 notes content.", "notes.pdf", 3, 1, document_id=doc_v2),
        TextChunk("Separate paper content.", "paper.pdf", 1, 1, document_id="3" * 64),
    ]
    embeddings = np.stack([_unit_vec(0), _unit_vec(0), _unit_vec(0), _unit_vec(0)])
    store.upsert_chunks(chunks, embeddings)

    listed = store.list_indexed_documents()
    legacy_id = next(d.document_id for d in listed if d.is_legacy)
    assert legacy_id is not None
    return store, legacy_id, doc_v1, doc_v2


def test_dense_retriever_filters_by_all_source_document_id_and_combined(
    tmp_path: Path,
) -> None:
    """DenseRetriever supports all-docs, source, document_id, and combined filters."""
    store, legacy_id, doc_v1, doc_v2 = _seed_store(tmp_path)
    try:
        embedder = SentenceTransformerEmbedder(model=_FakeModel())
        retriever = DenseRetriever(embedder=embedder, vector_store=store)

        all_results = retriever.retrieve("notes", top_k=10)
        assert len(all_results) == 4

        by_source = retriever.retrieve("notes", top_k=10, source="notes.pdf")
        assert len(by_source) == 3
        assert all(r.chunk.source == "notes.pdf" for r in by_source)

        by_v1 = retriever.retrieve("notes", top_k=10, document_id=doc_v1)
        assert len(by_v1) == 1
        assert by_v1[0].chunk.text == "Modern v1 notes content."
        assert by_v1[0].chunk.document_id == doc_v1

        by_v2 = retriever.retrieve("notes", top_k=10, document_id=doc_v2)
        assert len(by_v2) == 1
        assert by_v2[0].chunk.text == "Modern v2 notes content."

        by_legacy = retriever.retrieve("notes", top_k=10, document_id=legacy_id)
        assert len(by_legacy) == 1
        assert by_legacy[0].chunk.text == "Legacy notes content."
        assert by_legacy[0].chunk.source == "notes.pdf"

        combined = retriever.retrieve(
            "notes", top_k=10, source="notes.pdf", document_id=doc_v1
        )
        assert len(combined) == 1
        assert combined[0].chunk.document_id == doc_v1

        mismatched = retriever.retrieve(
            "notes", top_k=10, source="paper.pdf", document_id=doc_v1
        )
        assert mismatched == ()
    finally:
        store.close()


@pytest.mark.parametrize("bad_doc_id", ["", "   ", 123])
def test_dense_retriever_rejects_invalid_document_id(
    tmp_path: Path, bad_doc_id: object
) -> None:
    """Invalid document_id values raise InvalidRetrievalRequestError."""
    store = ChromaVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="invalid_doc_id",
        embedding_dimension=4,
    )
    try:
        retriever = DenseRetriever(
            embedder=SentenceTransformerEmbedder(model=_FakeModel()),
            vector_store=store,
        )
        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("query", document_id=bad_doc_id)  # type: ignore[arg-type]
    finally:
        store.close()


def test_grounded_rag_service_forwards_document_id_and_preserves_citations(
    tmp_path: Path,
) -> None:
    """GroundedRAGService forwards document_id and preserves citation provenance."""
    store, legacy_id, doc_v1, _ = _seed_store(tmp_path)
    try:
        retriever = DenseRetriever(
            embedder=SentenceTransformerEmbedder(model=_FakeModel()),
            vector_store=store,
        )
        fake_client = _FakeGeminiClient(response_text="Grounded answer [S1].")
        generator = GeminiAnswerGenerator(client=fake_client, load_env=False)
        service = GroundedRAGService(retriever=retriever, generator=generator)

        ans_v1 = service.answer_question("What is in notes?", document_id=doc_v1)
        assert ans_v1.is_abstention is False
        assert ans_v1.citations[0].source == "notes.pdf"
        assert ans_v1.citations[0].page_number == 2
        assert ans_v1.citations[0].chunk_index == 1

        ans_legacy = service.answer_question("What is in legacy?", document_id=legacy_id)
        assert ans_legacy.is_abstention is False
        assert ans_legacy.citations[0].source == "notes.pdf"
        assert ans_legacy.citations[0].page_number == 1
        assert ans_legacy.citations[0].chunk_index == 1
    finally:
        store.close()


def test_grounded_rag_service_abstains_without_gemini_call_when_no_chunks_match(
    tmp_path: Path,
) -> None:
    """Missing document_id returns abstention without calling Gemini."""
    store, _, _, _ = _seed_store(tmp_path)
    try:
        retriever = DenseRetriever(
            embedder=SentenceTransformerEmbedder(model=_FakeModel()),
            vector_store=store,
        )
        fake_client = _FakeGeminiClient()
        generator = GeminiAnswerGenerator(client=fake_client, load_env=False)
        service = GroundedRAGService(retriever=retriever, generator=generator)

        ans = service.answer_question("Anything?", document_id="f" * 64)
        assert ans.is_abstention is True
        assert ans.citations == ()
        assert fake_client.calls == []
    finally:
        store.close()


def test_grounded_rag_service_propagates_api_failure_without_exposing_key(
    tmp_path: Path,
) -> None:
    """API failure raises LLMGenerationError without leaking the API key."""
    store, _, doc_v1, _ = _seed_store(tmp_path)
    try:
        secret = "SUPER_SECRET_KEY_12345"
        retriever = DenseRetriever(
            embedder=SentenceTransformerEmbedder(model=_FakeModel()),
            vector_store=store,
        )
        fake_client = _FakeGeminiClient(
            error=RuntimeError(f"Upstream failure for {secret}")
        )
        generator = GeminiAnswerGenerator(
            api_key=secret,
            client=fake_client,
            load_env=False,
        )
        service = GroundedRAGService(retriever=retriever, generator=generator)

        with pytest.raises(LLMGenerationError) as exc_info:
            service.answer_question("Question?", document_id=doc_v1)

        assert secret not in str(exc_info.value)
    finally:
        store.close()


def test_dense_retriever_multi_document_ids_filtering_and_exclusion(
    tmp_path: Path,
) -> None:
    """document_ids filters across multiple selected IDs (including legacy) and excludes others."""
    store, legacy_id, doc_v1, doc_v2 = _seed_store(tmp_path)
    try:
        embedder = SentenceTransformerEmbedder(model=_FakeModel())
        retriever = DenseRetriever(embedder=embedder, vector_store=store)

        # Select v1 + legacy -> excludes v2 (same filename) and paper.pdf
        selected = retriever.retrieve(
            "notes", top_k=10, document_ids=[doc_v1, legacy_id, doc_v1]
        )
        assert len(selected) == 2
        assert {r.chunk.document_id for r in selected} == {doc_v1, legacy_id}
        assert all(r.chunk.source == "notes.pdf" for r in selected)

        # Single-item document_ids works identically to document_id
        single_via_list = retriever.retrieve("notes", top_k=10, document_ids=[doc_v2])
        assert len(single_via_list) == 1
        assert single_via_list[0].chunk.document_id == doc_v2
    finally:
        store.close()


@pytest.mark.parametrize(
    "bad_doc_ids",
    [
        [],
        (),
        "not-a-list",
        [""],
        ["   "],
        [123],
    ],
)
def test_dense_retriever_rejects_empty_or_invalid_document_ids(
    tmp_path: Path, bad_doc_ids: object
) -> None:
    """Empty or invalid document_ids never silently fall back to searching all docs."""
    store, _, doc_v1, _ = _seed_store(tmp_path)
    try:
        retriever = DenseRetriever(
            embedder=SentenceTransformerEmbedder(model=_FakeModel()),
            vector_store=store,
        )
        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("notes", document_ids=bad_doc_ids)  # type: ignore[arg-type]

        with pytest.raises(InvalidRetrievalRequestError):
            retriever.retrieve("notes", document_id=doc_v1, document_ids=[doc_v1])
    finally:
        store.close()


def test_grounded_rag_service_forwards_document_ids_and_preserves_citations(
    tmp_path: Path,
) -> None:
    """GroundedRAGService forwards document_ids and preserves citations across selected docs."""
    store, legacy_id, doc_v1, _ = _seed_store(tmp_path)
    try:
        retriever = DenseRetriever(
            embedder=SentenceTransformerEmbedder(model=_FakeModel()),
            vector_store=store,
        )
        fake_client = _FakeGeminiClient(
            response_text="Combined answer [S1] and [S2]."
        )
        generator = GeminiAnswerGenerator(client=fake_client, load_env=False)
        service = GroundedRAGService(retriever=retriever, generator=generator)

        ans = service.answer_question(
            "Compare notes versions?",
            top_k=5,
            document_ids=(doc_v1, legacy_id),
        )
        assert ans.is_abstention is False
        assert len(ans.citations) == 2
        assert {c.source for c in ans.citations} == {"notes.pdf"}
        assert {c.page_number for c in ans.citations} == {1, 2}
    finally:
        store.close()
