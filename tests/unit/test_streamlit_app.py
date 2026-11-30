"""Streamlit AppTest suite for the dark academic ML Compass application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.ml_compass.embeddings as embeddings_pkg
import src.ml_compass.generation as generation_pkg
import src.ml_compass.quiz as quiz_pkg
import src.ml_compass.retrieval as retrieval_pkg
import src.ml_compass.vector_store as vector_store_pkg
from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.generation import (
    GroundedAnswer,
    MissingConfigurationError,
    SourceCitation,
)
from src.ml_compass.quiz import QuizCitation, QuizConfig, QuizQuestion, QuizSet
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

    monkeypatch.setattr(
        embeddings_pkg, "SentenceTransformerEmbedder", lambda *a, **kw: embedder
    )
    monkeypatch.setattr(vector_store_pkg, "ChromaVectorStore", lambda *a, **kw: store)
    monkeypatch.setattr(retrieval_pkg, "DenseRetriever", lambda *a, **kw: object())
    monkeypatch.setattr(
        generation_pkg, "GeminiAnswerGenerator", lambda *a, **kw: object()
    )
    if rag_error is not None:

        def _raise_rag(*args: Any, **kwargs: Any) -> Any:
            raise rag_error

        monkeypatch.setattr(generation_pkg, "GroundedRAGService", _raise_rag)
    else:
        monkeypatch.setattr(
            generation_pkg, "GroundedRAGService", lambda *a, **kw: service
        )
    return store, service


def test_app_dashboard_empty_state_and_navigation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard renders hero, Quick Access, KB overview, and navigates cleanly."""
    store, _ = _patch_app_resources(monkeypatch, docs=())
    at = AppTest.from_file(str(APP_PATH)).run()

    assert not at.exception
    md = "\n".join(m.value for m in at.markdown)
    assert "Welcome to ML Compass" in md
    assert "Quick Access" in md
    assert "Knowledge Base Overview" in md
    assert store.closed is False

    # Quick Access button navigates to Knowledge Base
    at.button(key="qa_upload_pdfs").click().run()
    assert not at.exception
    assert at.sidebar.radio(key="active_nav").value == "Knowledge Base"
    assert any(b.key == "kb_index_btn" for b in at.button)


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
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()

    assert not at.exception
    metric_values = [m.value for m in at.sidebar.metric]
    assert "4" in metric_values
    assert "14" in metric_values

    options = at.selectbox(key="retrieval_scope").options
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
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()

    at.chat_input[0].set_value("What is gradient descent?").run()
    assert service.calls[-1]["document_id"] is None
    assert service.calls[-1]["source"] is None

    at.selectbox(key="retrieval_scope").set_value("notes.pdf · bbbbbbbb").run()
    at.chat_input[0].set_value("Explain version 2").run()
    assert service.calls[-1]["document_id"] == doc_v2_id

    at.selectbox(key="retrieval_scope").set_value("notes.pdf · legacy").run()
    at.chat_input[0].set_value("Explain legacy").run()
    assert service.calls[-1]["document_id"] == legacy_id

    assert len(at.chat_message) == 6
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "[S1]" in markdown_text
    assert "Page 2, Chunk 1" in markdown_text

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
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()

    at.chat_input[0].set_value("Unrelated question").run()
    assert not at.exception
    assert any("Insufficient context" in w.value for w in at.warning)
    assert not any("Source References" in e.label for e in at.expander)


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
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()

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

    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()
    at.selectbox(key="retrieval_scope").set_value("notes.pdf · aaaaaaaa").run()
    at.chat_input[0].set_value("Summarize v1").run()
    assert len(at.chat_message) == 2

    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()
    at.button(key=f"kb_delete_{doc_v1}").click().run()
    assert any("Confirm deletion of `notes.pdf · aaaaaaaa`" in w.value for w in at.warning)

    at.button(key=f"kb_confirm_delete_{doc_v1}").click().run()
    assert not at.exception
    assert store.deleted_ids == [doc_v1]
    assert [m.value for m in at.sidebar.metric] == ["1", "2"]

    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()
    assert at.selectbox(key="retrieval_scope").options == [
        "All indexed documents",
        "Selected documents (multi-select)",
        "notes.pdf",
    ]
    assert at.selectbox(key="retrieval_scope").value == "All indexed documents"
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
    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()

    at.button(key=f"kb_delete_{legacy_id}").click().run()
    at.button(key=f"kb_confirm_delete_{legacy_id}").click().run()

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
    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()

    at.checkbox(key="kb_select_all").check().run()
    assert at.checkbox(key=f"kb_select_{doc_a}").value is True
    assert at.checkbox(key=f"kb_select_{doc_b}").value is True

    at.button(key="kb_bulk_delete_btn").click().run()
    assert any("Delete 2 selected document(s)" in w.value for w in at.warning)

    at.button(key="kb_confirm_bulk_delete").click().run()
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
    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()

    at.button(key="kb_clear_all_btn").click().run()
    assert any("2 document(s) and 5 chunk(s)" in w.value for w in at.warning)

    at.button(key="kb_confirm_clear_all").click().run()
    assert not at.exception
    assert store.cleared is True
    assert [m.value for m in at.sidebar.metric] == ["0", "0"]


def test_app_surfaces_deletion_failure_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deletion errors are surfaced safely instead of failing silently."""
    doc_a = "a" * 64
    docs = (IndexedDocumentInfo("a.pdf", doc_a, 2, is_legacy=False),)
    store, _ = _patch_app_resources(monkeypatch, docs=docs)
    store.fail_on_delete = True
    at = AppTest.from_file(str(APP_PATH)).run()
    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()

    at.button(key=f"kb_delete_{doc_a}").click().run()
    at.button(key=f"kb_confirm_delete_{doc_a}").click().run()

    assert not at.exception
    assert any("Failed to delete" in e.value for e in at.error)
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
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()

    at.selectbox(key="retrieval_scope").set_value("Selected documents (multi-select)").run()
    assert not at.exception
    assert len(at.multiselect) == 1
    assert any("No documents are currently selected" in w.value for w in at.warning)
    assert at.chat_input[0].disabled is True
    assert service.calls == []

    at.multiselect[0].select("notes.pdf · aaaaaaaa").select("notes.pdf · legacy").run()
    assert at.chat_input[0].disabled is False
    at.chat_input[0].set_value("Compare v1 and legacy").run()

    assert not at.exception
    assert service.calls[0]["document_ids"] == (doc_v1, legacy_id)
    assert "[S1]" in "\n".join(m.value for m in at.markdown)

    # Delete v1 in Knowledge Base -> return to Chat -> stale label pruned
    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()
    at.button(key=f"kb_delete_{doc_v1}").click().run()
    at.button(key=f"kb_confirm_delete_{doc_v1}").click().run()
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()
    assert at.multiselect[0].value == ["notes.pdf · legacy"]

    # Delete legacy -> multiselect becomes empty and warns
    at.sidebar.radio(key="active_nav").set_value("Knowledge Base").run()
    at.button(key=f"kb_delete_{legacy_id}").click().run()
    at.button(key=f"kb_confirm_delete_{legacy_id}").click().run()
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()
    assert at.multiselect[0].value == []
    assert any("No documents are currently selected" in w.value for w in at.warning)
    assert at.chat_input[0].disabled is True


def test_app_quiz_studio_nav_attempt_locking_modal_and_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quiz Studio supports Previous/Next navigation, locking, st.dialog results, and Review."""
    doc_a = "aaaaaaaa11111111" + "0" * 48
    docs = (IndexedDocumentInfo("notes.pdf", doc_a, 3, is_legacy=False, page_count=2),)

    class _FakeQuizService:
        def __init__(self) -> None:
            self.configs: list[QuizConfig] = []

        def generate_quiz(self, config: QuizConfig) -> QuizSet:
            self.configs.append(config)
            chunk = RetrievedChunk(
                id=f"{doc_a}::p2::c1",
                chunk=TextChunk("GD minimizes loss.", "notes.pdf", 2, 1, document_id=doc_a),
                rank=1,
                distance=0.1,
                similarity_score=0.9,
            )
            q1 = QuizQuestion(
                question_id="Q1",
                question_type="True/False",
                prompt="Gradient descent minimizes loss.",
                options=("True", "False"),
                correct_answer="True",
                explanation="GD steps opposite the gradient.",
                citations=(QuizCitation("[S1]", chunk.id, "notes.pdf", 2, 1),),
            )
            q2 = QuizQuestion(
                question_id="Q2",
                question_type="True/False",
                prompt="Learning rate must be negative.",
                options=("True", "False"),
                correct_answer="False",
                explanation="Learning rate is positive.",
                citations=(QuizCitation("[S1]", chunk.id, "notes.pdf", 2, 1),),
            )
            return QuizSet(
                config=config,
                questions=(q1, q2),
                retrieved_chunks=(chunk,),
                model_name="gemini-3.8-flash",
            )

    fake_quiz_service = _FakeQuizService()
    _patch_app_resources(monkeypatch, docs=docs)
    monkeypatch.setattr(quiz_pkg, "GeminiQuizGenerator", lambda *a, **kw: object())
    monkeypatch.setattr(quiz_pkg, "QuizService", lambda *a, **kw: fake_quiz_service)

    at = AppTest.from_file(str(APP_PATH)).run()
    at.sidebar.radio(key="active_nav").set_value("Quiz Studio").run()
    assert not at.exception

    at.checkbox(key=f"quiz_doc_{doc_a}").check().run()
    at.button(key="quiz_generate_btn").click().run()
    assert not at.exception
    assert fake_quiz_service.configs[0].document_ids == (doc_a,)

    # Question 1: select True, go Next -> Question 2: select False
    at.radio(key="quiz_ans_Q1").set_value("True").run()
    at.button(key="quiz_next_btn").click().run()
    at.radio(key="quiz_ans_Q2").set_value("False").run()

    # Go Previous -> Q1 answer preserved
    at.button(key="quiz_prev_btn").click().run()
    assert at.radio(key="quiz_ans_Q1").value == "True"

    # Submit -> locks attempt & opens modal -> Review Answers
    at.button(key="quiz_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["quiz_locked"] is True
    assert at.session_state["show_quiz_results_modal"] is True

    at.button(key="modal_review_answers_btn").click().run()
    assert not at.exception
    review_md = "\n".join(m.value for m in at.markdown)
    assert "GD steps opposite the gradient." in review_md
    assert "Page 2 (c.1)" in review_md

    # Try Another Quiz returns to setup
    at.button(key="quiz_new_btn").click().run()
    assert not at.exception
    assert any(b.key == "quiz_generate_btn" for b in at.button)


def test_app_quiz_studio_recovers_after_retrieval_timeout_and_json_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieval, timeout, and malformed JSON errors clear loading and allow recovery."""
    from src.ml_compass.quiz import QuizGenerationError
    from src.ml_compass.retrieval import RetrievalError

    doc_a = "aaaaaaaa11111111" + "0" * 48
    docs = (IndexedDocumentInfo("notes.pdf", doc_a, 3, is_legacy=False, page_count=2),)

    class _FlakyQuizService:
        def __init__(self) -> None:
            self.attempt = 0

        def generate_quiz(self, config: QuizConfig) -> QuizSet:
            self.attempt += 1
            if self.attempt == 1:
                raise RetrievalError("ChromaDB connection error")
            if self.attempt == 2:
                raise QuizGenerationError("Gemini quiz request timed out after 45s.")
            if self.attempt == 3:
                raise QuizGenerationError("Gemini returned malformed JSON for the quiz.")

            chunk = RetrievedChunk(
                id=f"{doc_a}::p1::c1",
                chunk=TextChunk("GD minimizes loss.", "notes.pdf", 1, 1, document_id=doc_a),
                rank=1,
                distance=0.1,
                similarity_score=0.9,
            )
            q1 = QuizQuestion(
                question_id="Q1",
                question_type="True/False",
                prompt="GD minimizes loss.",
                options=("True", "False"),
                correct_answer="True",
                explanation="GD steps opposite gradient.",
                citations=(QuizCitation("[S1]", chunk.id, "notes.pdf", 1, 1),),
            )
            return QuizSet(
                config=config,
                questions=(q1,),
                retrieved_chunks=(chunk,),
                model_name="gemini-3.8-flash",
            )

    _patch_app_resources(monkeypatch, docs=docs)
    monkeypatch.setattr(quiz_pkg, "GeminiQuizGenerator", lambda *a, **kw: object())
    monkeypatch.setattr(quiz_pkg, "QuizService", lambda *a, **kw: _FlakyQuizService())

    at = AppTest.from_file(str(APP_PATH)).run()
    at.sidebar.radio(key="active_nav").set_value("Quiz Studio").run()

    # Empty selection keeps Generate Quiz disabled
    assert at.button(key="quiz_generate_btn").disabled is True

    at.checkbox(key=f"quiz_doc_{doc_a}").check().run()
    assert at.button(key="quiz_generate_btn").disabled is False

    # 1. Retrieval error -> surfaced cleanly, quiz_generating reset
    at.button(key="quiz_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["quiz_generating"] is False
    assert any("ChromaDB connection error" in e.value for e in at.error)

    # 2. Timeout error -> surfaced cleanly, quiz_generating reset
    at.button(key="quiz_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["quiz_generating"] is False
    assert any("timed out" in e.value for e in at.error)

    # 3. Malformed JSON error -> surfaced cleanly, quiz_generating reset
    at.button(key="quiz_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["quiz_generating"] is False
    assert any("malformed JSON" in e.value for e in at.error)

    # 4. Recovery succeeds on next click
    at.button(key="quiz_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["quiz_generating"] is False
    assert at.session_state["quiz_stage"] == "attempt"
    assert at.session_state["active_quiz_set"] is not None


def test_app_config_fingerprint_tracks_env_changes_and_respects_shell_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Config fingerprint updates on .env changes without overwriting shell env vars."""
    import app as ml_compass_app

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=key_one\nGEMINI_MODEL=gemini-3.6-flash\n", encoding="utf-8")

    monkeypatch.setitem(ml_compass_app._INITIAL_PROCESS_ENV, "GEMINI_API_KEY", None)
    monkeypatch.setitem(ml_compass_app._INITIAL_PROCESS_ENV, "GEMINI_MODEL", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    fp_1 = ml_compass_app._get_gemini_config_fingerprint(env_file)
    key_1, model_1 = ml_compass_app._resolve_gemini_runtime_config(env_file)
    assert key_1 == "key_one"
    assert model_1 == "gemini-3.6-flash"
    assert "key_one" not in fp_1

    env_file.write_text("GEMINI_API_KEY=key_two\nGEMINI_MODEL=gemini-3.8-flash\n", encoding="utf-8")
    fp_2 = ml_compass_app._get_gemini_config_fingerprint(env_file)
    key_2, model_2 = ml_compass_app._resolve_gemini_runtime_config(env_file)
    assert fp_2 != fp_1
    assert key_2 == "key_two"
    assert model_2 == "gemini-3.8-flash"

    # Intentional shell env override takes precedence over .env
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-shell")
    key_3, model_3 = ml_compass_app._resolve_gemini_runtime_config(env_file)
    assert key_3 == "key_two"
    assert model_3 == "gemini-custom-shell"


def test_app_chatbot_surfaces_classified_llm_generation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chatbot displays classified LLMGenerationError instead of a generic mask."""
    from src.ml_compass.generation import LLMGenerationError

    docs = (IndexedDocumentInfo("paper.pdf", "c" * 64, 2, is_legacy=False),)
    _patch_app_resources(
        monkeypatch,
        docs=docs,
        rag_service=_FakeUIRAGService(
            error=LLMGenerationError(
                "Gemini service is temporarily unavailable (HTTP 503). Please try again shortly."
            )
        ),
    )
    at = AppTest.from_file(str(APP_PATH)).run()
    at.sidebar.radio(key="active_nav").set_value("AI Research Chat").run()
    at.chat_input[0].set_value("Explain backprop").run()

    assert not at.exception
    assert any("HTTP 503" in e.value for e in at.error)
