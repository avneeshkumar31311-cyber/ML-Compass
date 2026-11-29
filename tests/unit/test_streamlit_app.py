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
from src.ml_compass.vector_store import IndexedDocumentInfo, VectorStoreError

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


class _FakeUIEmbedder:
    """Minimal fake embedder for AppTest."""


class _FakeUIVectorStore:
    """Fake vector store supporting KB listing, deletion, and clear operations."""

    def __init__(
        self,
        docs: tuple[IndexedDocumentInfo, ...] = (),
        *,
        fail_on_delete: bool = False,
    ) -> None:
        self._docs = list(docs)
        self.fail_on_delete = fail_on_delete
        self.deleted_ids: list[str] = []
        self.cleared = False
        self.closed = False

    def list_indexed_documents(self) -> tuple[IndexedDocumentInfo, ...]:
        return tuple(self._docs)

    def count(self) -> int:
        return sum(d.chunk_count for d in self._docs)

    def delete_by_document_id(self, document_id: str) -> None:
        if self.fail_on_delete:
            raise VectorStoreError("Simulated delete failure")
        self.deleted_ids.append(document_id)
        self._docs = [d for d in self._docs if d.document_id != document_id]

    def clear_collection(self) -> int:
        if self.fail_on_delete:
            raise VectorStoreError("Simulated clear failure")
        removed = self.count()
        self._docs.clear()
        self.cleared = True
        return removed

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
        document_ids: tuple[str, ...] | None = None,
    ) -> GroundedAnswer:
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "source": source,
                "document_id": document_id,
                "document_ids": document_ids,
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
        "Selected documents (multi-select)",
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


def test_app_individual_delete_same_name_doc_refreshes_scope_and_keeps_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting one same-name doc preserves the other, resets stale scope, and keeps chat."""
    doc_v1 = "aaaaaaaa11111111" + "0" * 48
    doc_v2 = "bbbbbbbb22222222" + "0" * 48
    docs = (
        IndexedDocumentInfo("notes.pdf", doc_v1, 3, is_legacy=False, page_count=2),
        IndexedDocumentInfo("notes.pdf", doc_v2, 2, is_legacy=False, page_count=1),
    )
    store, _ = _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    # Select v1 and ask a question so chat history contains a citation to it
    at.selectbox[0].set_value("notes.pdf · aaaaaaaa").run()
    at.chat_input[0].set_value("Summarize v1").run()
    assert len(at.chat_message) == 2

    # Click Delete on v1 -> confirmation appears -> Confirm Delete
    at.sidebar.button(key=f"kb_delete_{doc_v1}").click().run()
    assert any("Delete `notes.pdf · aaaaaaaa`" in w.value for w in at.sidebar.warning)

    at.sidebar.button(key=f"kb_confirm_delete_{doc_v1}").click().run()
    assert not at.exception
    assert store.deleted_ids == [doc_v1]
    assert [m.value for m in at.sidebar.metric] == ["1", "2"]
    assert at.selectbox[0].options == [
        "All indexed documents",
        "Selected documents (multi-select)",
        "notes.pdf",
    ]
    assert at.selectbox[0].value == "All indexed documents"
    # Existing chat history with citation to deleted doc still renders safely
    assert len(at.chat_message) == 2


def test_app_legacy_document_deletion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy documents can be deleted independently via confirmation."""
    legacy_id = "legacy:1234567890abcdef"
    modern_id = "cccccccc33333333" + "0" * 48
    docs = (
        IndexedDocumentInfo("notes.pdf", legacy_id, 4, is_legacy=True, page_count=2),
        IndexedDocumentInfo("notes.pdf", modern_id, 2, is_legacy=False, page_count=1),
    )
    store, _ = _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    at.sidebar.button(key=f"kb_delete_{legacy_id}").click().run()
    at.sidebar.button(key=f"kb_confirm_delete_{legacy_id}").click().run()

    assert not at.exception
    assert store.deleted_ids == [legacy_id]
    assert [m.value for m in at.sidebar.metric] == ["1", "2"]


def test_app_bulk_select_all_and_delete_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select All toggles all document checkboxes and bulk delete removes selected docs."""
    doc_a = "aaaaaaaa11111111" + "0" * 48
    doc_b = "bbbbbbbb22222222" + "0" * 48
    docs = (
        IndexedDocumentInfo("a.pdf", doc_a, 2, is_legacy=False),
        IndexedDocumentInfo("b.pdf", doc_b, 3, is_legacy=False),
    )
    store, _ = _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    # Toggle Select All -> both checkboxes checked -> Delete Selected -> Confirm
    at.sidebar.checkbox(key="kb_select_all").check().run()
    assert at.sidebar.checkbox(key=f"kb_select_{doc_a}").value is True
    assert at.sidebar.checkbox(key=f"kb_select_{doc_b}").value is True

    at.sidebar.button(key="kb_bulk_delete_btn").click().run()
    assert any("Delete 2 selected document(s)" in w.value for w in at.sidebar.warning)

    at.sidebar.button(key="kb_confirm_bulk_delete").click().run()
    assert not at.exception
    assert set(store.deleted_ids) == {doc_a, doc_b}
    assert [m.value for m in at.sidebar.metric] == ["0", "0"]


def test_app_clear_all_documents_requires_confirmation_and_clears_kb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clear All displays affected counts, confirms, and clears the Knowledge Base."""
    docs = (
        IndexedDocumentInfo("a.pdf", "a" * 64, 2, is_legacy=False),
        IndexedDocumentInfo("b.pdf", "b" * 64, 3, is_legacy=False),
    )
    store, _ = _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    at.sidebar.button(key="kb_clear_all_btn").click().run()
    assert any(
        "2 document(s) and 5 chunk(s)" in w.value for w in at.sidebar.warning
    )

    at.sidebar.button(key="kb_confirm_clear_all").click().run()
    assert not at.exception
    assert store.cleared is True
    assert [m.value for m in at.sidebar.metric] == ["0", "0"]


def test_app_surfaces_deletion_failure_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deletion errors are surfaced in the sidebar instead of failing silently."""
    doc_a = "a" * 64
    docs = (IndexedDocumentInfo("a.pdf", doc_a, 2, is_legacy=False),)
    store, _ = _patch_app_resources(monkeypatch, docs=docs)
    store.fail_on_delete = True
    at = AppTest.from_file(str(APP_PATH)).run()

    at.sidebar.button(key=f"kb_delete_{doc_a}").click().run()
    at.sidebar.button(key=f"kb_confirm_delete_{doc_a}").click().run()

    assert not at.exception
    assert any("Failed to delete" in e.value for e in at.sidebar.error)
    assert [m.value for m in at.sidebar.metric] == ["1", "2"]


def test_app_multi_document_selection_empty_guard_and_stale_deletion_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-select forwards document_ids, guards empty selection, and prunes deleted docs."""
    doc_v1 = "aaaaaaaa11111111" + "0" * 48
    doc_v2 = "bbbbbbbb22222222" + "0" * 48
    legacy_id = "legacy:1234567890abcdef"
    docs = (
        IndexedDocumentInfo("notes.pdf", doc_v1, 3, is_legacy=False, page_count=2),
        IndexedDocumentInfo("notes.pdf", doc_v2, 2, is_legacy=False, page_count=1),
        IndexedDocumentInfo("notes.pdf", legacy_id, 4, is_legacy=True, page_count=2),
    )
    store, service = _patch_app_resources(monkeypatch, docs=docs)
    at = AppTest.from_file(str(APP_PATH)).run()

    # Switch to multi-select mode -> empty selection shows warning and disables chat_input
    at.selectbox[0].set_value("Selected documents (multi-select)").run()
    assert not at.exception
    assert len(at.multiselect) == 1
    assert any("No documents are currently selected" in w.value for w in at.warning)
    assert at.chat_input[0].disabled is True
    assert service.calls == []

    # Select v1 and legacy -> chat_input enabled -> forwards exact document_ids tuple
    at.multiselect[0].select("notes.pdf · aaaaaaaa").select("notes.pdf · legacy").run()
    assert at.chat_input[0].disabled is False
    at.chat_input[0].set_value("Compare v1 and legacy").run()

    assert not at.exception
    assert len(service.calls) == 1
    assert service.calls[0]["document_ids"] == (doc_v1, legacy_id)
    assert service.calls[0]["document_id"] is None
    assert service.calls[0]["source"] is None
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "[S1]" in markdown_text

    # Delete v1 via sidebar -> stale label pruned from multiselect, legacy remains selected
    at.sidebar.button(key=f"kb_delete_{doc_v1}").click().run()
    at.sidebar.button(key=f"kb_confirm_delete_{doc_v1}").click().run()
    assert not at.exception
    assert store.deleted_ids == [doc_v1]
    assert at.multiselect[0].value == ["notes.pdf · legacy"]

    # Delete legacy too -> multiselect becomes empty and warns instead of searching all docs
    at.sidebar.button(key=f"kb_delete_{legacy_id}").click().run()
    at.sidebar.button(key=f"kb_confirm_delete_{legacy_id}").click().run()
    assert not at.exception
    assert at.multiselect[0].value == []
    assert any("No documents are currently selected" in w.value for w in at.warning)
    assert at.chat_input[0].disabled is True
