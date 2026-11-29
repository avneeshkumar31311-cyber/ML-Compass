"""Streamlit AppTest suite for the Phase 4.1 ML Compass UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.ml_compass.embeddings as embeddings_pkg
import src.ml_compass.generation as generation_pkg
import src.ml_compass.retrieval as retrieval_pkg
import src.ml_compass.vector_store as vector_store_pkg
from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.generation import (
    GroundedAnswer,
    MissingConfigurationError,
    SourceCitation,
)
from src.ml_compass.retrieval.models import RetrievedChunk
from src.ml_compass.vector_store import IndexedDocumentInfo

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


class _FakeUIEmbedder:
    """Minimal fake embedder for AppTest."""


class _FakeUIVectorStore:
    """Fake vector store returning configurable IndexedDocumentInfo entries."""

    def __init__(self, docs: tuple[IndexedDocumentInfo, ...] = ()) -> None:
        self._docs = docs
        self.closed = False

    def list_indexed_documents(self) -> tuple[IndexedDocumentInfo, ...]:
        return self._docs

    def count(self) -> int:
        return sum(d.chunk_count for d in self._docs)

    def close(self) -> None:
        self.closed = True


class _FakeUIRAGService:
    """Fake GroundedRAGService recording calls and returning canned responses."""

    def __init__(
        self,
        *,
        abstain: bool = False,
        error: Exception | None = None,
    ) -> None:
        self.abstain = abstain
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def answer_question(
        self,
        question: str,
        *,
        top_k: int = 5,
        source: str | None = None,
        document_id: str | None = None,
    ) -> GroundedAnswer:
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "source": source,
                "document_id": document_id,
            }
        )
        if self.error is not None:
            raise self.error

        if self.abstain:
            return GroundedAnswer(
                question=question,
                answer="INSUFFICIENT_CONTEXT: Not enough information in the retrieved chunks.",
                citations=(),
                retrieved_chunks=(),
                is_abstention=True,
                model_name="gemini-3.8-flash",
            )

        chunk = RetrievedChunk(
            id="doc::p2::c1",
            chunk=TextChunk(
                text="Gradient descent updates parameters iteratively.",
                source=source or "notes.pdf",
                page_number=2,
                chunk_index=1,
                document_id=document_id,
            ),
            rank=1,
            distance=0.1,
            similarity_score=0.9,
        )
        return GroundedAnswer(
            question=question,
            answer="Gradient descent minimizes loss iteratively [S1].",
            citations=(
                SourceCitation(
                    marker="[S1]",
                    chunk_id="doc::p2::c1",
                    source=source or "notes.pdf",
                    page_number=2,
                    chunk_index=1,
                ),
            ),
            retrieved_chunks=(chunk,),
            is_abstention=False,
            model_name="gemini-3.8-flash",
        )

    def close(self) -> None:
        self.closed = True


def _patch_app_resources(
    monkeypatch: pytest.MonkeyPatch,
    *,
    docs: tuple[IndexedDocumentInfo, ...] = (),
    rag_service: _FakeUIRAGService | None = None,
    rag_error: Exception | None = None,
) -> tuple[_FakeUIVectorStore, _FakeUIRAGService]:
    st.cache_resource.clear()
    store = _FakeUIVectorStore(docs=docs)
    embedder = _FakeUIEmbedder()
    service = rag_service or _FakeUIRAGService()

    monkeypatch.setattr(embeddings_pkg, "SentenceTransformerEmbedder", lambda *a, **kw: embedder)
    monkeypatch.setattr(vector_store_pkg, "ChromaVectorStore", lambda *a, **kw: store)
    monkeypatch.setattr(retrieval_pkg, "DenseRetriever", lambda *a, **kw: object())
    monkeypatch.setattr(generation_pkg, "GeminiAnswerGenerator", lambda *a, **kw: object())
    if rag_error is not None:
        def _raise_rag(*args: Any, **kwargs: Any) -> Any:
            raise rag_error

        monkeypatch.setattr(generation_pkg, "GroundedRAGService", _raise_rag)
    else:
        monkeypatch.setattr(generation_pkg, "GroundedRAGService", lambda *a, **kw: service)
    return store, service


def test_app_empty_state_renders_controls_and_sidebar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App starts cleanly with empty KB state, sidebar upload controls, and chat input."""
    store, _ = _patch_app_resources(monkeypatch, docs=())
    at = AppTest.from_file(str(APP_PATH)).run()

    assert not at.exception
    assert at.title[0].value == "ML Compass"
    assert any("Upload & Index PDFs" in s.value for s in at.sidebar.subheader)
    assert any("Knowledge Base" in s.value for s in at.sidebar.subheader)
    assert any(b.label == "Index Uploaded PDFs" for b in at.sidebar.button)
    assert len(at.chat_input) == 1
    assert any("No documents are currently indexed" in i.value for i in at.info)
    assert store.closed is False


def test_app_displays_persistent_counts_and_unambiguous_same_name_and_legacy_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-name modern versions and legacy records receive distinct selector labels."""
    docs = (
        IndexedDocumentInfo("notes.pdf", "aaaaaaaa11111111" + "0" * 48, 3, is_legacy=False),
        IndexedDocumentInfo("notes.pdf", "bbbbbbbb22222222" + "0" * 48, 2, is_legacy=False),
        IndexedDocumentInfo("notes.pdf", "legacy:1234567890abcdef", 4, is_legacy=True),
        IndexedDocumentInfo("paper.pdf", "cccccccc33333333" + "0" * 48, 5, is_legacy=False),
    )
    _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    assert not at.exception
    metric_values = [m.value for m in at.sidebar.metric]
    assert "4" in metric_values
    assert "14" in metric_values

    options = at.selectbox[0].options
    assert options == [
        "All indexed documents",
        "notes.pdf · aaaaaaaa",
        "notes.pdf · bbbbbbbb",
        "notes.pdf · legacy",
        "paper.pdf",
    ]


def test_app_passes_selected_document_id_and_all_docs_filter_and_persists_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting modern, legacy, or all documents forwards the expected filter and persists chat."""
    doc_v2_id = "bbbbbbbb22222222" + "0" * 48
    legacy_id = "legacy:1234567890abcdef"
    docs = (
        IndexedDocumentInfo("notes.pdf", "aaaaaaaa11111111" + "0" * 48, 3, is_legacy=False),
        IndexedDocumentInfo("notes.pdf", doc_v2_id, 2, is_legacy=False),
        IndexedDocumentInfo("notes.pdf", legacy_id, 4, is_legacy=True),
    )
    store, service = _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    # 1. All documents -> no filter
    at.chat_input[0].set_value("What is gradient descent?").run()
    assert service.calls[-1]["document_id"] is None
    assert service.calls[-1]["source"] is None

    # 2. Specific modern version -> document_id filter
    at.selectbox[0].set_value("notes.pdf · bbbbbbbb").run()
    at.chat_input[0].set_value("Explain version 2").run()
    assert service.calls[-1]["document_id"] == doc_v2_id
    assert service.calls[-1]["source"] is None

    # 3. Legacy document -> legacy document_id filter
    at.selectbox[0].set_value("notes.pdf · legacy").run()
    at.chat_input[0].set_value("Explain legacy").run()
    assert service.calls[-1]["document_id"] == legacy_id
    assert service.calls[-1]["source"] is None

    # Chat history persists across reruns (3 user + 3 assistant = 6 messages)
    assert len(at.chat_message) == 6
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "[S1]" in markdown_text
    assert "Page 2, Chunk 1" in markdown_text

    # Clear Chat resets history
    clear_btn = next(b for b in at.button if b.label == "Clear Chat")
    clear_btn.click().run()
    assert len(at.chat_message) == 0
    assert store.closed is False
    assert service.closed is False


def test_app_renders_abstention_distinctly_from_grounded_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abstention renders a warning banner and no citations."""
    docs = (IndexedDocumentInfo("paper.pdf", "c" * 64, 2, is_legacy=False),)
    service = _FakeUIRAGService(abstain=True)
    _patch_app_resources(monkeypatch, docs=docs, rag_service=service)
    at = AppTest.from_file(str(APP_PATH)).run()

    at.chat_input[0].set_value("Unrelated question").run()
    assert not at.exception
    assert any("Insufficient context" in w.value for w in at.warning)
    assert not any("Sources & Citations" in e.label for e in at.expander)


def test_app_handles_missing_config_and_backend_errors_without_exposing_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MissingConfigurationError displays safe guidance without revealing secrets."""
    secret = "AIzaSyFakeSecretDoNotExpose123"
    docs = (IndexedDocumentInfo("paper.pdf", "c" * 64, 2, is_legacy=False),)
    _patch_app_resources(
        monkeypatch,
        docs=docs,
        rag_error=MissingConfigurationError(f"Missing key {secret}"),
    )
    at = AppTest.from_file(str(APP_PATH)).run()

    at.chat_input[0].set_value("Explain backprop").run()
    assert not at.exception
    error_text = "\n".join(e.value for e in at.error)
    assert "GEMINI_API_KEY" in error_text
    assert secret not in error_text
