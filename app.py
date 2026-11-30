"""Streamlit dark academic SaaS workspace for ML Compass."""

from __future__ import annotations

import hashlib
import html
import logging
import os
from pathlib import Path
import time
from typing import Any

from dotenv import dotenv_values
import streamlit as st

from src.ml_compass import APP_SUBTITLE, APP_TITLE, APP_VERSION
from src.ml_compass.app_services import (
    FileIndexingOutcome,
    UploadedPDF,
    clear_knowledge_base,
    delete_document_by_id,
    delete_documents_bulk,
    index_uploaded_pdfs,
)
from src.ml_compass.embeddings import EmbeddingError, SentenceTransformerEmbedder
from src.ml_compass.generation import (
    DEFAULT_GEMINI_MODEL,
    GeminiAnswerGenerator,
    GenerationError,
    GroundedAnswer,
    GroundedRAGService,
    InvalidCitationError,
    InvalidGenerationRequestError,
    LLMGenerationError,
    MissingConfigurationError,
)
from src.ml_compass.quiz import (
    DEFAULT_QUESTION_COUNT,
    DIFFICULTIES,
    MAX_QUESTION_COUNT,
    QUESTION_TYPES,
    GeminiQuizGenerator,
    InsufficientQuizContextError,
    InvalidQuizRequestError,
    QuizConfig,
    QuizError,
    QuizEvaluationError,
    QuizGenerationError,
    QuizResult,
    QuizService,
    QuizSet,
    evaluate_quiz,
)
from src.ml_compass.retrieval import DenseRetriever, RetrievalError
from src.ml_compass.ui import (
    PALETTE,
    inject_theme_css,
    render_citation_chips,
    render_document_card,
    render_hero,
    render_metric_card,
    render_quick_access_card,
    render_quiz_question_card,
    render_score_modal_visualization,
    render_top_bar,
    svg_icon,
)
from src.ml_compass.vector_store import (
    ChromaVectorStore,
    IndexedDocumentInfo,
    VectorStoreError,
)

ALL_SOURCES_LABEL = "All indexed documents"
SELECTED_DOCS_LABEL = "Selected documents (multi-select)"
NAV_DASHBOARD = "Dashboard"
NAV_KB = "Knowledge Base"
NAV_CHAT = "AI Research Chat"
NAV_QUIZ = "Quiz Studio"
NAV_OPTIONS = (NAV_DASHBOARD, NAV_KB, NAV_CHAT, NAV_QUIZ)
DEFAULT_TOP_K = 5
quiz_logger = logging.getLogger("ml_compass.quiz")
_INITIAL_PROCESS_ENV: dict[str, str | None] = {
    "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY"),
    "GEMINI_MODEL": os.environ.get("GEMINI_MODEL"),
}


def _resolve_gemini_runtime_config(
    env_path: Path | None = None,
) -> tuple[str | None, str]:
    """Resolve (api_key, model_name) respecting shell env overrides and .env updates."""
    target_env = env_path if env_path is not None else Path(".env")
    dotenv_map = dotenv_values(target_env) if target_env.is_file() else {}

    def _pick(key: str) -> str:
        current_env = os.environ.get(key)
        initial_env = _INITIAL_PROCESS_ENV.get(key)
        # Intentional shell override at startup or explicit runtime/test mutation
        if initial_env is not None and initial_env.strip():
            return (current_env or initial_env).strip()
        if current_env is not None and current_env != initial_env:
            return current_env.strip()
        file_val = dotenv_map.get(key)
        if isinstance(file_val, str) and file_val.strip():
            return file_val.strip()
        return (current_env or "").strip()

    api_key = _pick("GEMINI_API_KEY") or None
    model_name = _pick("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    return api_key, model_name


def _get_gemini_config_fingerprint(env_path: Path | None = None) -> str:
    """Return a non-secret SHA-256 fingerprint of effective Gemini config."""
    target_env = env_path if env_path is not None else Path(".env")
    env_mtime = target_env.stat().st_mtime_ns if target_env.is_file() else 0
    api_key, model_name = _resolve_gemini_runtime_config(target_env)
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update((api_key or "").encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(env_mtime).encode("utf-8"))
    return hasher.hexdigest()[:16]


def configure_page() -> None:
    """Configure Streamlit page metadata and layout."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )


@st.cache_resource(show_spinner=False)
def get_embedder() -> SentenceTransformerEmbedder:
    """Return the cached SentenceTransformer embedder instance."""
    return SentenceTransformerEmbedder()


@st.cache_resource(show_spinner=False)
def get_vector_store() -> ChromaVectorStore:
    """Return the cached persistent ChromaDB vector store."""
    return ChromaVectorStore()


@st.cache_resource(show_spinner=False)
def get_retriever() -> DenseRetriever:
    """Return the cached dense retriever backed by cached embedder and store."""
    return DenseRetriever(
        embedder=get_embedder(),
        vector_store=get_vector_store(),
    )


@st.cache_resource(show_spinner=False)
def get_gemini_generator(config_fingerprint: str = "") -> GeminiAnswerGenerator:
    """Return the cached Gemini answer generator keyed by config fingerprint."""
    _ = config_fingerprint
    api_key, model_name = _resolve_gemini_runtime_config()
    return GeminiAnswerGenerator(
        api_key=api_key,
        model_name=model_name,
        load_env=(api_key is None),
    )


@st.cache_resource(show_spinner=False)
def get_rag_service(config_fingerprint: str = "") -> GroundedRAGService:
    """Return the cached grounded RAG orchestration service."""
    return GroundedRAGService(
        retriever=get_retriever(),
        generator=get_gemini_generator(config_fingerprint),
    )


@st.cache_resource(show_spinner=False)
def get_quiz_generator(config_fingerprint: str = "") -> GeminiQuizGenerator:
    """Return the cached Gemini quiz generator keyed by config fingerprint."""
    _ = config_fingerprint
    api_key, model_name = _resolve_gemini_runtime_config()
    return GeminiQuizGenerator(
        api_key=api_key,
        model_name=model_name,
        load_env=(api_key is None),
    )


@st.cache_resource(show_spinner=False)
def get_quiz_service(config_fingerprint: str = "") -> QuizService:
    """Return the cached QuizService."""
    return QuizService(
        retriever=get_retriever(),
        generator=get_quiz_generator(config_fingerprint),
    )


def _get_configured_model_label() -> str:
    """Return configured model name safely without reading or exposing secrets."""
    _, model_name = _resolve_gemini_runtime_config()
    return model_name


def _init_session_state() -> None:
    """Initialize UI-only session state containers."""
    defaults: dict[str, Any] = {
        "active_nav": NAV_DASHBOARD,
        "chat_messages": [],
        "last_indexing_outcomes": (),
        "last_kb_action_outcomes": (),
        "pending_single_delete_id": None,
        "pending_bulk_delete_ids": (),
        "pending_clear_all": False,
        "saved_retrieval_scope": ALL_SOURCES_LABEL,
        "saved_retrieval_selected_labels": [],
        "quiz_stage": "setup",
        "active_quiz_set": None,
        "active_quiz_result": None,
        "quiz_current_index": 0,
        "quiz_answers": {},
        "quiz_locked": False,
        "quiz_generating": False,
        "show_quiz_results_modal": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _navigate_to(view: str) -> None:
    """Schedule navigation to a workspace view on next rerun."""
    st.session_state["pending_nav"] = view


def _serialize_grounded_answer(
    result: GroundedAnswer,
    *,
    source_label: str,
) -> dict[str, Any]:
    """Convert a GroundedAnswer into a session-state-friendly dictionary."""
    return {
        "role": "assistant",
        "answer": result.answer,
        "is_abstention": result.is_abstention,
        "model_name": result.model_name,
        "source_label": source_label,
        "citations": [
            {
                "marker": citation.marker,
                "source": citation.source,
                "page_number": citation.page_number,
                "chunk_index": citation.chunk_index,
            }
            for citation in result.citations
        ],
    }


def _build_document_labels(
    indexed_docs: tuple[IndexedDocumentInfo, ...],
) -> list[tuple[str, IndexedDocumentInfo]]:
    """Build unambiguous display labels for indexed documents and legacy records."""
    name_counts: dict[str, int] = {}
    for doc in indexed_docs:
        name_counts[doc.source] = name_counts.get(doc.source, 0) + 1

    labeled: list[tuple[str, IndexedDocumentInfo]] = []
    for doc in indexed_docs:
        has_same_name_peers = name_counts[doc.source] > 1
        if doc.is_legacy or doc.document_id is None:
            label = (
                f"{doc.source} · legacy"
                if has_same_name_peers
                else f"{doc.source} (legacy)"
            )
        elif has_same_name_peers:
            label = f"{doc.source} · {doc.document_id[:8]}"
        else:
            label = doc.source
        labeled.append((label, doc))
    return labeled


def _doc_key(doc: IndexedDocumentInfo) -> str:
    """Return a stable widget key suffix for an indexed document."""
    return doc.document_id or f"no_id::{doc.source}"


def _doc_short_id(doc: IndexedDocumentInfo) -> str:
    """Return a human-readable short document ID for display."""
    if not doc.document_id:
        return "legacy"
    if doc.is_legacy and doc.document_id.startswith("legacy:"):
        return f"legacy:{doc.document_id[7:15]}"
    return doc.document_id[:8]


def _clear_kb_selection_state() -> None:
    """Reset pending confirmation flags and schedule checkbox reset on next rerun."""
    st.session_state["pending_single_delete_id"] = None
    st.session_state["pending_bulk_delete_ids"] = ()
    st.session_state["pending_clear_all"] = False
    st.session_state["reset_kb_selections"] = True


def _render_sidebar(
    *,
    doc_count: int,
    chunk_count: int,
) -> str:
    """Render the dark sidebar shell with navigation and live KB summary."""
    pending_nav = st.session_state.pop("pending_nav", None)
    if pending_nav in NAV_OPTIONS:
        st.session_state["active_nav"] = pending_nav

    with st.sidebar:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.15rem;">'
            f'{svg_icon("compass", size=22, color=PALETTE["accent_primary"])}'
            f'<span style="font-family:\'Cormorant Garamond\',serif;font-size:1.55rem;'
            f'font-weight:700;color:{PALETTE["text_primary"]};">{APP_TITLE}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"v{APP_VERSION} · Academic RAG Workspace")
        st.divider()

        active_nav = st.radio(
            "Workspace Navigation",
            options=list(NAV_OPTIONS),
            key="active_nav",
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("Knowledge Base Summary")
        col_d, col_c = st.columns(2)
        col_d.metric("Documents", doc_count)
        col_c.metric("Chunks", chunk_count)

    return str(active_nav)


def _render_dashboard_view(
    *,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
    model_name: str,
) -> None:
    """Render the Dashboard with wave hero, Quick Access cards, and KB overview."""
    render_hero(
        doc_count=len(indexed_docs),
        chunk_count=total_chunks,
        model_name=model_name,
    )

    if st.button(
        "Start Exploring",
        key="dash_start_exploring",
        type="primary",
    ):
        target = NAV_CHAT if total_chunks > 0 else NAV_KB
        _navigate_to(target)
        st.rerun()

    st.markdown("### Quick Access")
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        render_quick_access_card(
            title="Upload PDFs",
            description="Ingest, chunk, and index machine learning PDFs into ChromaDB.",
            icon_name="upload",
            accent="purple",
        )
        if st.button("Open Knowledge Base", key="qa_upload_pdfs", use_container_width=True):
            _navigate_to(NAV_KB)
            st.rerun()
    with col2:
        render_quick_access_card(
            title="Ask Questions",
            description="Query indexed documents with verified source and page citations.",
            icon_name="chat",
            accent="teal",
        )
        if st.button("Open AI Research Chat", key="qa_ask_questions", use_container_width=True):
            _navigate_to(NAV_CHAT)
            st.rerun()
    with col3:
        render_quick_access_card(
            title="Take a Quiz",
            description="Generate grounded Multiple Choice or True/False assessments.",
            icon_name="quiz",
            accent="gold",
        )
        if st.button("Open Quiz Studio", key="qa_take_quiz", use_container_width=True):
            _navigate_to(NAV_QUIZ)
            st.rerun()

    st.markdown("### Knowledge Base Overview")
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        render_metric_card(
            label="Indexed Documents",
            value=str(len(indexed_docs)),
            accent="purple",
        )
    with m2:
        render_metric_card(
            label="Indexed Chunks",
            value=str(total_chunks),
            accent="teal",
        )
    with m3:
        kb_status = "Ready" if total_chunks > 0 else "Empty"
        render_metric_card(
            label="Knowledge Base Status",
            value=kb_status,
            accent="gold",
        )

    st.write("")
    if st.button("Manage Documents", key="dash_manage_docs"):
        _navigate_to(NAV_KB)
        st.rerun()


def _render_indexing_outcomes(outcomes: tuple[FileIndexingOutcome, ...]) -> None:
    """Display per-file results from the most recent indexing run."""
    if not outcomes:
        return
    st.caption("Last indexing run:")
    for outcome in outcomes:
        if outcome.success and outcome.skipped_duplicate:
            st.info(f"**{outcome.filename}**: {outcome.message}")
        elif outcome.success:
            st.success(f"**{outcome.filename}**: {outcome.message}")
        else:
            st.error(f"**{outcome.filename}**: {outcome.message}")


def _render_kb_action_outcomes() -> None:
    """Display results from the most recent Knowledge Base deletion or clear action."""
    outcomes = st.session_state.get("last_kb_action_outcomes", ())
    for success, message in outcomes:
        if success:
            st.success(message)
        else:
            st.error(message)


def _render_knowledge_base_view(
    *,
    embedder: SentenceTransformerEmbedder,
    vector_store: ChromaVectorStore,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
) -> tuple[IndexedDocumentInfo, ...]:
    """Render PDF upload/indexing and Knowledge Base Management screen."""
    st.markdown("## Knowledge Base")
    st.caption("Upload PDFs, inspect indexed document versions, and manage persistent storage.")

    col_up, col_stat = st.columns([1.4, 1], gap="large")
    with col_up:
        with st.container(border=True):
            st.markdown("#### Upload & Index PDFs")
            uploaded_files = st.file_uploader(
                "Select PDF documents",
                type=["pdf"],
                accept_multiple_files=True,
                key="pdf_uploader",
                help="Upload one or more text-based PDFs to index into persistent ChromaDB.",
            )
            index_clicked = st.button(
                "Index Uploaded PDFs",
                key="kb_index_btn",
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            )

            if index_clicked and uploaded_files:
                payloads = [
                    UploadedPDF(filename=uploaded.name, content=uploaded.getvalue())
                    for uploaded in uploaded_files
                ]
                progress_bar = st.progress(0.0, text="Preparing to index PDFs...")

                def _update_progress(current: int, total: int, filename: str) -> None:
                    progress_bar.progress(
                        (current - 1) / total,
                        text=f"Indexing ({current}/{total}): {filename}",
                    )

                with st.spinner("Extracting, chunking, embedding, and indexing PDFs..."):
                    outcomes = index_uploaded_pdfs(
                        payloads,
                        embedder=embedder,
                        vector_store=vector_store,
                        progress_callback=_update_progress,
                    )
                progress_bar.progress(1.0, text="Indexing complete.")
                st.session_state["last_indexing_outcomes"] = outcomes
                indexed_docs = vector_store.list_indexed_documents()
                total_chunks = sum(d.chunk_count for d in indexed_docs)

            _render_indexing_outcomes(st.session_state.get("last_indexing_outcomes", ()))

    with col_stat:
        render_metric_card(
            label="Indexed Documents",
            value=str(len(indexed_docs)),
            accent="purple",
        )
        st.write("")
        render_metric_card(
            label="Total Indexed Chunks",
            value=str(total_chunks),
            accent="teal",
        )

    st.divider()
    _render_kb_action_outcomes()

    if not indexed_docs:
        st.info(
            "No documents have been indexed yet. Upload one or more PDFs above to begin."
        )
        return indexed_docs

    labeled_docs = _build_document_labels(indexed_docs)
    doc_keys = [_doc_key(doc) for _, doc in labeled_docs]

    if st.session_state.pop("reset_kb_selections", False):
        st.session_state["kb_select_all"] = False
        for key in doc_keys:
            st.session_state[f"kb_select_{key}"] = False

    st.markdown("#### Indexed Documents")
    for label, doc in labeled_docs:
        key = _doc_key(doc)
        render_document_card(
            source=doc.source,
            short_id=_doc_short_id(doc),
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            is_legacy=doc.is_legacy,
        )
        if st.button("Delete Document", key=f"kb_delete_{key}"):
            st.session_state["pending_single_delete_id"] = key
            st.session_state["pending_bulk_delete_ids"] = ()
            st.session_state["pending_clear_all"] = False

        if st.session_state.get("pending_single_delete_id") == key:
            st.warning(
                f"Confirm deletion of `{label}` ({doc.chunk_count} chunk(s), ID `{_doc_short_id(doc)}`)?"
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "Confirm Delete",
                    key=f"kb_confirm_delete_{key}",
                    type="primary",
                    use_container_width=True,
                ):
                    outcome = delete_document_by_id(doc, vector_store=vector_store)
                    st.session_state["last_kb_action_outcomes"] = (
                        (outcome.success, outcome.message),
                    )
                    _clear_kb_selection_state()
                    st.rerun()
            with c2:
                if st.button(
                    "Cancel",
                    key=f"kb_cancel_delete_{key}",
                    use_container_width=True,
                ):
                    st.session_state["pending_single_delete_id"] = None
                    st.rerun()

    st.divider()
    st.markdown("#### Bulk Operations")

    def _toggle_select_all() -> None:
        val = bool(st.session_state.get("kb_select_all", False))
        for k in doc_keys:
            st.session_state[f"kb_select_{k}"] = val

    st.checkbox("Select All", key="kb_select_all", on_change=_toggle_select_all)

    selected_docs: list[IndexedDocumentInfo] = []
    for label, doc in labeled_docs:
        key = _doc_key(doc)
        if st.checkbox(label, key=f"kb_select_{key}"):
            selected_docs.append(doc)

    col_bulk, col_clear = st.columns(2)
    with col_bulk:
        if st.button(
            "Delete Selected",
            key="kb_bulk_delete_btn",
            disabled=not selected_docs,
            use_container_width=True,
        ):
            st.session_state["pending_bulk_delete_ids"] = tuple(
                d.document_id for d in selected_docs if d.document_id
            )
            st.session_state["pending_single_delete_id"] = None
            st.session_state["pending_clear_all"] = False

    with col_clear:
        if st.button(
            "Clear All Documents",
            key="kb_clear_all_btn",
            use_container_width=True,
        ):
            st.session_state["pending_clear_all"] = True
            st.session_state["pending_single_delete_id"] = None
            st.session_state["pending_bulk_delete_ids"] = ()

    pending_bulk_ids = set(st.session_state.get("pending_bulk_delete_ids", ()))
    if pending_bulk_ids:
        bulk_targets = [d for d in indexed_docs if d.document_id in pending_bulk_ids]
        if bulk_targets:
            target_lines = "\n".join(
                f"- `{d.source}` (`{_doc_short_id(d)}`, {d.chunk_count} chunk(s))"
                for d in bulk_targets
            )
            st.warning(f"Delete {len(bulk_targets)} selected document(s)?\n{target_lines}")
            b1, b2 = st.columns(2)
            with b1:
                if st.button(
                    "Confirm Delete Selected",
                    key="kb_confirm_bulk_delete",
                    type="primary",
                    use_container_width=True,
                ):
                    outcomes = delete_documents_bulk(
                        bulk_targets, vector_store=vector_store
                    )
                    st.session_state["last_kb_action_outcomes"] = tuple(
                        (o.success, o.message) for o in outcomes
                    )
                    _clear_kb_selection_state()
                    st.rerun()
            with b2:
                if st.button(
                    "Cancel",
                    key="kb_cancel_bulk_delete",
                    use_container_width=True,
                ):
                    st.session_state["pending_bulk_delete_ids"] = ()
                    st.rerun()

    if st.session_state.get("pending_clear_all"):
        st.warning(
            f"Clear entire Knowledge Base? This will delete all {len(indexed_docs)} "
            f"document(s) and {total_chunks} chunk(s) while preserving the ChromaDB collection."
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button(
                "Confirm Clear All",
                key="kb_confirm_clear_all",
                type="primary",
                use_container_width=True,
            ):
                success, _, message = clear_knowledge_base(vector_store=vector_store)
                st.session_state["last_kb_action_outcomes"] = ((success, message),)
                _clear_kb_selection_state()
                st.rerun()
        with c2:
            if st.button(
                "Cancel",
                key="kb_cancel_clear_all",
                use_container_width=True,
            ):
                st.session_state["pending_clear_all"] = False
                st.rerun()

    return indexed_docs


def _render_assistant_message(message: dict[str, Any]) -> None:
    """Render an assistant response with citation chips and abstention distinction."""
    is_abstention = bool(message.get("is_abstention", False))
    answer_text = str(message.get("answer", ""))
    model_name = str(message.get("model_name", ""))
    source_label = str(message.get("source_label", ALL_SOURCES_LABEL))
    citations = message.get("citations", [])

    if is_abstention:
        st.warning("Insufficient context in the indexed documents.")
        st.markdown(answer_text)
        st.caption(f"Abstention · Model: `{model_name}` · Scope: `{source_label}`")
        return

    st.markdown(answer_text)
    st.caption(f"Grounded Answer · Model: `{model_name}` · Scope: `{source_label}`")
    render_citation_chips(citations)

    with st.expander(f"Source References ({len(citations)})", expanded=False):
        if not citations:
            st.caption("No citations returned.")
        else:
            for citation in citations:
                st.markdown(
                    f"- **{citation['marker']}** `{citation['source']}` "
                    f"— Page {citation['page_number']}, Chunk {citation['chunk_index']}"
                )


def _format_rag_error(exc: Exception) -> str:
    """Map backend exceptions to safe, user-facing error messages."""
    if isinstance(exc, MissingConfigurationError):
        return (
            "Gemini API configuration is missing. Configure `GEMINI_API_KEY` in "
            "your `.env` file or environment and try again."
        )
    if isinstance(exc, (InvalidGenerationRequestError, InvalidQuizRequestError)):
        return str(exc)
    if isinstance(exc, InsufficientQuizContextError):
        return str(exc)
    if isinstance(exc, InvalidCitationError):
        return (
            "The generated answer failed citation integrity verification and was "
            "rejected. Please try rephrasing your question."
        )
    if isinstance(exc, (LLMGenerationError, QuizGenerationError)):
        return str(exc)
    if isinstance(
        exc,
        (GenerationError, QuizError, RetrievalError, EmbeddingError, VectorStoreError),
    ):
        return f"Unable to complete the request: {exc}"
    return "An unexpected error occurred while processing your request."


def _render_chat_view(
    *,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
) -> None:
    """Render the AI Research Chat interface."""
    st.markdown("## AI Research Chat")
    st.caption("Ask grounded questions across all, one, or multiple indexed documents.")

    labeled_docs = _build_document_labels(indexed_docs)
    doc_by_label = dict(labeled_docs)
    doc_labels = [label for label, _ in labeled_docs]
    valid_labels = set(doc_labels)

    saved_multi = st.session_state.get("saved_retrieval_selected_labels", [])
    pruned_multi = [lbl for lbl in saved_multi if lbl in valid_labels]
    st.session_state["saved_retrieval_selected_labels"] = pruned_multi
    has_existing_multi_widget = "retrieval_selected_labels" in st.session_state
    if has_existing_multi_widget:
        st.session_state["retrieval_selected_labels"] = [
            lbl
            for lbl in st.session_state["retrieval_selected_labels"]
            if lbl in valid_labels
        ]

    scope_options = (
        [ALL_SOURCES_LABEL, SELECTED_DOCS_LABEL, *doc_labels]
        if doc_labels
        else [ALL_SOURCES_LABEL]
    )
    saved_scope = st.session_state.get("saved_retrieval_scope", ALL_SOURCES_LABEL)
    if saved_scope not in scope_options:
        saved_scope = ALL_SOURCES_LABEL
    st.session_state["saved_retrieval_scope"] = saved_scope
    if "retrieval_scope" not in st.session_state:
        st.session_state["retrieval_scope"] = saved_scope
    elif st.session_state["retrieval_scope"] not in scope_options:
        st.session_state["retrieval_scope"] = ALL_SOURCES_LABEL

    col_filter, col_clear = st.columns([4, 1], vertical_alignment="bottom")
    with col_filter:
        selected_scope = st.selectbox(
            "Retrieval Scope",
            options=scope_options,
            key="retrieval_scope",
            disabled=(total_chunks == 0),
        )
        st.session_state["saved_retrieval_scope"] = selected_scope
    with col_clear:
        if st.button(
            "Clear Chat",
            use_container_width=True,
            disabled=(len(st.session_state["chat_messages"]) == 0),
        ):
            st.session_state["chat_messages"] = []
            st.rerun()

    selected_multi_labels: list[str] = []
    if selected_scope == SELECTED_DOCS_LABEL and total_chunks > 0:
        if has_existing_multi_widget:
            selected_multi_labels = st.multiselect(
                "Select documents for retrieval",
                options=doc_labels,
                key="retrieval_selected_labels",
                placeholder="Choose one or more indexed documents...",
            )
        else:
            selected_multi_labels = st.multiselect(
                "Select documents for retrieval",
                options=doc_labels,
                default=pruned_multi,
                key="retrieval_selected_labels",
                placeholder="Choose one or more indexed documents...",
            )
        st.session_state["saved_retrieval_selected_labels"] = selected_multi_labels

    is_empty_multi_selection = (
        selected_scope == SELECTED_DOCS_LABEL and len(selected_multi_labels) == 0
    )

    if total_chunks == 0:
        st.info(
            "No documents are currently indexed. Open **Knowledge Base** to upload and index PDFs."
        )
    elif is_empty_multi_selection:
        st.warning(
            "No documents are currently selected. Select at least one document above "
            "or switch Retrieval Scope to **All indexed documents**."
        )
    elif not st.session_state["chat_messages"]:
        st.info(
            f"Knowledge base ready ({len(indexed_docs)} document(s), {total_chunks} chunks). "
            "Ask a question below to receive a grounded answer with source citations."
        )

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_assistant_message(message)

    question = st.chat_input(
        "Ask a question about your indexed ML documents...",
        disabled=(total_chunks == 0 or is_empty_multi_selection),
    )

    if question:
        cleaned_question = question.strip()
        if not cleaned_question:
            st.warning("Please enter a non-empty question.")
            return

        if selected_scope == SELECTED_DOCS_LABEL and not selected_multi_labels:
            st.warning(
                "No documents are currently selected. Select at least one document "
                "before asking a question."
            )
            return

        source_filter: str | None = None
        document_id_filter: str | None = None
        document_ids_filter: tuple[str, ...] | None = None
        scope_display_label = selected_scope

        if selected_scope == SELECTED_DOCS_LABEL:
            selected_docs = [doc_by_label[lbl] for lbl in selected_multi_labels]
            if len(selected_docs) == 1 and selected_docs[0].document_id is None:
                source_filter = selected_docs[0].source
            else:
                document_ids_filter = tuple(
                    doc.document_id for doc in selected_docs if doc.document_id
                )
                if not document_ids_filter:
                    st.warning("Selected documents lack valid document IDs.")
                    return
            scope_display_label = (
                selected_multi_labels[0]
                if len(selected_multi_labels) == 1
                else f"{len(selected_multi_labels)} docs: {', '.join(selected_multi_labels)}"
            )
        elif selected_scope != ALL_SOURCES_LABEL:
            selected_doc = doc_by_label.get(selected_scope)
            if selected_doc is not None:
                if selected_doc.document_id is None:
                    source_filter = selected_doc.source
                else:
                    document_id_filter = selected_doc.document_id

        st.session_state["chat_messages"].append(
            {"role": "user", "content": cleaned_question}
        )
        with st.chat_message("user"):
            st.markdown(cleaned_question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating grounded answer..."):
                try:
                    rag_service = get_rag_service(_get_gemini_config_fingerprint())
                    result = rag_service.answer_question(
                        cleaned_question,
                        top_k=DEFAULT_TOP_K,
                        source=source_filter,
                        document_id=document_id_filter,
                        document_ids=document_ids_filter,
                    )
                except Exception as exc:
                    st.error(_format_rag_error(exc))
                else:
                    serialized = _serialize_grounded_answer(
                        result,
                        source_label=scope_display_label,
                    )
                    st.session_state["chat_messages"].append(serialized)
                    _render_assistant_message(serialized)


@st.dialog("Assessment Results", width="large")
def _show_results_dialog(result: QuizResult) -> None:
    """Centered animated assessment results modal."""
    render_score_modal_visualization(
        score=result.score,
        total=result.total,
        percentage=result.percentage,
        correct_count=result.correct_count,
        incorrect_count=result.incorrect_count,
    )
    st.write("")
    col_rev, col_new = st.columns(2, gap="medium")
    with col_rev:
        if st.button(
            "Review Answers",
            key="modal_review_answers_btn",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["show_quiz_results_modal"] = False
            st.session_state["quiz_stage"] = "results"
            st.rerun()
    with col_new:
        if st.button(
            "Try Another Quiz",
            key="modal_try_another_btn",
            use_container_width=True,
        ):
            st.session_state["show_quiz_results_modal"] = False
            st.session_state["quiz_stage"] = "setup"
            st.session_state["active_quiz_set"] = None
            st.session_state["active_quiz_result"] = None
            st.session_state["quiz_answers"] = {}
            st.session_state["quiz_locked"] = False
            st.session_state["quiz_current_index"] = 0
            st.rerun()


def _render_quiz_setup(
    *,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
) -> None:
    """Render the two-column Quiz Studio setup screen."""
    st.markdown("## Quiz Studio")
    st.caption("Author source-grounded assessments from selected Knowledge Base documents.")

    if total_chunks == 0 or not indexed_docs:
        st.info(
            "No documents are currently indexed. Open **Knowledge Base** to upload PDFs first."
        )
        return

    labeled_docs = _build_document_labels(indexed_docs)
    doc_keys = [_doc_key(doc) for _, doc in labeled_docs]

    col_docs, col_cfg = st.columns([1.15, 1], gap="large")
    selected_quiz_docs: list[IndexedDocumentInfo] = []

    with col_docs:
        with st.container(border=True):
            st.markdown("#### 1. Source Documents")

            def _toggle_quiz_all() -> None:
                val = bool(st.session_state.get("quiz_select_all", False))
                for k in doc_keys:
                    st.session_state[f"quiz_doc_{k}"] = val

            st.checkbox("Select All Documents", key="quiz_select_all", on_change=_toggle_quiz_all)

            for label, doc in labeled_docs:
                key = _doc_key(doc)
                checked = st.checkbox(label, key=f"quiz_doc_{key}")
                render_document_card(
                    source=doc.source,
                    short_id=_doc_short_id(doc),
                    page_count=doc.page_count,
                    chunk_count=doc.chunk_count,
                    is_legacy=doc.is_legacy,
                    selected=checked,
                )
                if checked:
                    selected_quiz_docs.append(doc)

            if not selected_quiz_docs:
                st.warning("Select at least one document to enable quiz generation.")

    with col_cfg:
        with st.container(border=True):
            st.markdown("#### 2. Assessment Configuration")
            difficulty = st.selectbox(
                "Difficulty",
                options=list(DIFFICULTIES),
                index=1,
                key="quiz_difficulty",
            )
            question_count = st.slider(
                "Question Count",
                min_value=1,
                max_value=MAX_QUESTION_COUNT,
                value=DEFAULT_QUESTION_COUNT,
                key="quiz_count",
            )
            question_type = st.selectbox(
                "Question Format",
                options=list(QUESTION_TYPES),
                index=2,
                key="quiz_type",
            )
            topic = st.text_input(
                "Optional Topic Focus",
                placeholder="e.g., Gradient Descent, Regularization, Attention...",
                key="quiz_topic",
            )
            generate_clicked = st.button(
                "Generate Quiz",
                key="quiz_generate_btn",
                type="primary",
                use_container_width=True,
                disabled=(not selected_quiz_docs or bool(st.session_state.get("quiz_generating", False))),
            )

    if generate_clicked and selected_quiz_docs and not st.session_state.get("quiz_generating", False):
        t_start = time.perf_counter()
        quiz_logger.info("QUIZ_GENERATION_STARTED selected_docs=%d", len(selected_quiz_docs))

        doc_ids = tuple(d.document_id for d in selected_quiz_docs if d.document_id)
        if not doc_ids:
            st.error("Selected documents do not have valid document IDs.")
            return

        config = QuizConfig(
            document_ids=doc_ids,
            difficulty=difficulty,
            question_count=question_count,
            question_type=question_type,
            topic=topic.strip() or None,
        )
        quiz_logger.info(
            "DOCUMENT_SELECTION_VALIDATED doc_count=%d question_count=%d difficulty=%s",
            len(doc_ids),
            config.question_count,
            config.difficulty,
        )

        st.session_state["quiz_generating"] = True
        quiz_set: QuizSet | None = None
        try:
            with st.spinner("Retrieving context and authoring grounded quiz questions..."):
                quiz_service = get_quiz_service(_get_gemini_config_fingerprint())
                quiz_set = quiz_service.generate_quiz(config)
        except Exception as exc:
            st.error(_format_rag_error(exc))
        else:
            st.session_state["active_quiz_set"] = quiz_set
            st.session_state["active_quiz_result"] = None
            st.session_state["quiz_answers"] = {}
            st.session_state["quiz_locked"] = False
            st.session_state["quiz_current_index"] = 0
            st.session_state["show_quiz_results_modal"] = False
            st.session_state["quiz_stage"] = "attempt"
            quiz_logger.info(
                "SESSION_STATE_SAVED questions=%d",
                len(quiz_set.questions),
            )
            quiz_logger.info(
                "QUIZ_GENERATION_COMPLETED elapsed_ms=%.2f",
                (time.perf_counter() - t_start) * 1000,
            )
        finally:
            st.session_state["quiz_generating"] = False

        if quiz_set is not None:
            st.rerun()


def _render_quiz_attempt(quiz_set: QuizSet) -> None:
    """Render the Quiz Attempt screen with Previous/Next navigation and answer locking."""
    st.markdown("## Quiz Attempt")
    total = len(quiz_set.questions)
    idx = max(0, min(total - 1, int(st.session_state.get("quiz_current_index", 0))))
    st.session_state["quiz_current_index"] = idx

    answers_map: dict[str, str] = st.session_state.get("quiz_answers", {})
    answered_count = sum(
        1 for q in quiz_set.questions if answers_map.get(q.question_id) in q.options
    )
    st.progress(
        answered_count / total if total else 0.0,
        text=f"Overall Progress: {answered_count} of {total} answered",
    )

    question = quiz_set.questions[idx]
    render_quiz_question_card(
        index=idx + 1,
        total=total,
        question_type=question.question_type,
        difficulty=quiz_set.config.difficulty,
        prompt=question.prompt,
    )

    saved_choice = answers_map.get(question.question_id)
    default_index = (
        list(question.options).index(saved_choice)
        if saved_choice in question.options
        else None
    )
    locked = bool(st.session_state.get("quiz_locked", False))

    chosen = st.radio(
        f"Answer for Question {idx + 1}",
        options=list(question.options),
        index=default_index,
        key=f"quiz_ans_{question.question_id}",
        disabled=locked,
        label_visibility="collapsed",
    )
    if not locked and chosen is not None:
        answers_map[question.question_id] = chosen
        st.session_state["quiz_answers"] = answers_map

    col_prev, col_next, col_sub, col_back = st.columns(4)
    with col_prev:
        if st.button(
            "Previous",
            key="quiz_prev_btn",
            disabled=(idx == 0),
            use_container_width=True,
        ):
            st.session_state["quiz_current_index"] = idx - 1
            st.rerun()
    with col_next:
        if st.button(
            "Next",
            key="quiz_next_btn",
            disabled=(idx >= total - 1),
            use_container_width=True,
        ):
            st.session_state["quiz_current_index"] = idx + 1
            st.rerun()
    with col_sub:
        submit_clicked = st.button(
            "Submit Quiz",
            key="quiz_submit_btn",
            type="primary",
            disabled=locked,
            use_container_width=True,
        )
    with col_back:
        if st.button(
            "Back to Setup",
            key="quiz_back_to_setup_btn",
            use_container_width=True,
        ):
            st.session_state["quiz_stage"] = "setup"
            st.session_state["active_quiz_set"] = None
            st.session_state["quiz_answers"] = {}
            st.session_state["quiz_locked"] = False
            st.rerun()

    if submit_clicked and not locked:
        try:
            result = evaluate_quiz(quiz_set, answers_map)
        except QuizEvaluationError as exc:
            st.warning(str(exc))
        else:
            st.session_state["active_quiz_result"] = result
            st.session_state["quiz_locked"] = True
            st.session_state["show_quiz_results_modal"] = True
            st.session_state["quiz_stage"] = "results"
            st.rerun()


def _render_quiz_results(result: QuizResult) -> None:
    """Render the detailed Answer Review screen after modal dismissal."""
    st.markdown("## Assessment Review")
    st.caption(
        f"Score: {result.score}/{result.total} ({result.percentage:.1f}%) · "
        f"Correct: {result.correct_count} · Needs Review: {result.incorrect_count} · "
        f"Attempt Locked"
    )

    col_reopen, col_new = st.columns([1, 1])
    with col_reopen:
        if st.button("Open Score Summary Modal", key="quiz_reopen_modal_btn"):
            st.session_state["show_quiz_results_modal"] = True
            st.rerun()
    with col_new:
        if st.button("Try Another Quiz", key="quiz_new_btn", type="primary"):
            st.session_state["quiz_stage"] = "setup"
            st.session_state["active_quiz_set"] = None
            st.session_state["active_quiz_result"] = None
            st.session_state["quiz_answers"] = {}
            st.session_state["quiz_locked"] = False
            st.session_state["show_quiz_results_modal"] = False
            st.rerun()

    st.divider()
    for idx, qr in enumerate(result.question_results, start=1):
        q = qr.question
        card_class = "mlc-review-correct" if qr.is_correct else "mlc-review-needs"
        status_label = "Correct" if qr.is_correct else "Needs Review"
        citations_html = "".join(
            f'<span class="mlc-citation-chip">{html.escape(c.marker)} '
            f'{html.escape(c.source)} · Page {c.page_number} (c.{c.chunk_index})</span>'
            for c in q.citations
        )
        st.markdown(
            f"""
            <div class="{card_class}">
              <div style="font-weight:700;color:{PALETTE['text_primary']};margin-bottom:0.3rem;">
                Question {idx} · {status_label}
              </div>
              <div style="font-weight:600;color:{PALETTE['text_primary']};margin-bottom:0.45rem;">
                {html.escape(q.prompt)}
              </div>
              <div style="font-size:0.9rem;color:{PALETTE['text_primary']};margin-bottom:0.3rem;">
                <strong>Your answer:</strong> {html.escape(qr.user_answer)} &nbsp;|&nbsp;
                <strong>Correct answer:</strong> {html.escape(q.correct_answer)}
              </div>
              <div style="font-size:0.88rem;color:{PALETTE['text_secondary']};margin-bottom:0.5rem;">
                {html.escape(q.explanation)}
              </div>
              <div>{citations_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_quiz_studio(
    *,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
) -> None:
    """Dispatch between Quiz Studio setup, attempt, and results views."""
    stage = st.session_state.get("quiz_stage", "setup")
    quiz_set = st.session_state.get("active_quiz_set")
    quiz_result = st.session_state.get("active_quiz_result")

    if stage == "results" and isinstance(quiz_result, QuizResult):
        if st.session_state.get("show_quiz_results_modal"):
            _show_results_dialog(quiz_result)
        _render_quiz_results(quiz_result)
    elif stage == "attempt" and isinstance(quiz_set, QuizSet):
        _render_quiz_attempt(quiz_set)
    else:
        _render_quiz_setup(indexed_docs=indexed_docs, total_chunks=total_chunks)


def main() -> None:
    """Run the ML Compass Streamlit application."""
    configure_page()
    inject_theme_css()
    _init_session_state()

    try:
        embedder = get_embedder()
        vector_store = get_vector_store()
        indexed_docs = vector_store.list_indexed_documents()
        total_chunks = vector_store.count()
    except (EmbeddingError, VectorStoreError) as exc:
        st.error(f"Failed to initialize local knowledge-base backend: {exc}")
        return

    active_nav = _render_sidebar(
        doc_count=len(indexed_docs),
        chunk_count=total_chunks,
    )
    model_name = _get_configured_model_label()
    render_top_bar(
        active_nav=active_nav,
        doc_count=len(indexed_docs),
        chunk_count=total_chunks,
        model_name=model_name,
    )

    if active_nav == NAV_KB:
        _render_knowledge_base_view(
            embedder=embedder,
            vector_store=vector_store,
            indexed_docs=indexed_docs,
            total_chunks=total_chunks,
        )
    elif active_nav == NAV_CHAT:
        _render_chat_view(
            indexed_docs=indexed_docs,
            total_chunks=total_chunks,
        )
    elif active_nav == NAV_QUIZ:
        _render_quiz_studio(
            indexed_docs=indexed_docs,
            total_chunks=total_chunks,
        )
    else:
        _render_dashboard_view(
            indexed_docs=indexed_docs,
            total_chunks=total_chunks,
            model_name=model_name,
        )


if __name__ == "__main__":
    main()
