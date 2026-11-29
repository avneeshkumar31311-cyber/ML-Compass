"""Streamlit PDF upload and grounded Q&A interface for ML Compass."""

from __future__ import annotations

from typing import Any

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
    GeminiAnswerGenerator,
    GenerationError,
    GroundedAnswer,
    GroundedRAGService,
    InvalidCitationError,
    InvalidGenerationRequestError,
    LLMGenerationError,
    MissingConfigurationError,
)
from src.ml_compass.retrieval import DenseRetriever, RetrievalError
from src.ml_compass.vector_store import (
    ChromaVectorStore,
    IndexedDocumentInfo,
    VectorStoreError,
)

ALL_SOURCES_LABEL = "All indexed documents"
SELECTED_DOCS_LABEL = "Selected documents (multi-select)"
DEFAULT_TOP_K = 5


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
def get_gemini_generator() -> GeminiAnswerGenerator:
    """Return the cached Gemini answer generator."""
    return GeminiAnswerGenerator()


@st.cache_resource(show_spinner=False)
def get_rag_service() -> GroundedRAGService:
    """Return the cached grounded RAG orchestration service."""
    return GroundedRAGService(
        retriever=get_retriever(),
        generator=get_gemini_generator(),
    )


def _init_session_state() -> None:
    """Initialize UI-only session state containers."""
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "last_indexing_outcomes" not in st.session_state:
        st.session_state["last_indexing_outcomes"] = ()
    if "last_kb_action_outcomes" not in st.session_state:
        st.session_state["last_kb_action_outcomes"] = ()
    if "pending_single_delete_id" not in st.session_state:
        st.session_state["pending_single_delete_id"] = None
    if "pending_bulk_delete_ids" not in st.session_state:
        st.session_state["pending_bulk_delete_ids"] = ()
    if "pending_clear_all" not in st.session_state:
        st.session_state["pending_clear_all"] = False
    if "retrieval_scope" not in st.session_state:
        st.session_state["retrieval_scope"] = ALL_SOURCES_LABEL
    if "retrieval_selected_labels" not in st.session_state:
        st.session_state["retrieval_selected_labels"] = []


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


def _format_doc_metadata(doc: IndexedDocumentInfo) -> str:
    """Format document ID, optional page count, chunk count, and legacy status."""
    parts = [f"ID: `{_doc_short_id(doc)}`"]
    if doc.page_count is not None:
        parts.append(f"{doc.page_count} page(s)")
    parts.append(f"{doc.chunk_count} chunk(s)")
    if doc.is_legacy:
        parts.append("Legacy")
    return " · ".join(parts)


def _clear_kb_selection_state() -> None:
    """Reset pending confirmation flags and schedule checkbox reset on next rerun."""
    st.session_state["pending_single_delete_id"] = None
    st.session_state["pending_bulk_delete_ids"] = ()
    st.session_state["pending_clear_all"] = False
    st.session_state["reset_kb_selections"] = True


def _render_kb_action_outcomes() -> None:
    """Display results from the most recent Knowledge Base deletion or clear action."""
    outcomes = st.session_state.get("last_kb_action_outcomes", ())
    if not outcomes:
        return
    for success, message in outcomes:
        if success:
            st.success(message)
        else:
            st.error(message)


def _render_knowledge_base_management(
    *,
    vector_store: ChromaVectorStore,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
) -> None:
    """Render Knowledge Base metrics, document list, individual/bulk delete, and Clear All."""
    st.divider()
    st.subheader("Knowledge Base")
    col_docs, col_chunks = st.columns(2)
    col_docs.metric("Documents", len(indexed_docs))
    col_chunks.metric("Chunks", total_chunks)

    _render_kb_action_outcomes()

    if not indexed_docs:
        st.info(
            "No documents have been indexed yet. Upload and index PDFs above to get started."
        )
        return

    labeled_docs = _build_document_labels(indexed_docs)
    doc_keys = [_doc_key(doc) for _, doc in labeled_docs]

    if st.session_state.pop("reset_kb_selections", False):
        st.session_state["kb_select_all"] = False
        for key in doc_keys:
            st.session_state[f"kb_select_{key}"] = False

    st.caption("Indexed documents:")
    for label, doc in labeled_docs:
        key = _doc_key(doc)
        with st.container(border=True):
            st.markdown(f"**{doc.source}**")
            st.caption(_format_doc_metadata(doc))
            if st.button(
                "Delete",
                key=f"kb_delete_{key}",
                use_container_width=True,
            ):
                st.session_state["pending_single_delete_id"] = key
                st.session_state["pending_bulk_delete_ids"] = ()
                st.session_state["pending_clear_all"] = False

            if st.session_state.get("pending_single_delete_id") == key:
                st.warning(
                    f"Delete `{label}` ({doc.chunk_count} chunk(s), ID `{_doc_short_id(doc)}`)?"
                )
                col_confirm, col_cancel = st.columns(2)
                with col_confirm:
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
                with col_cancel:
                    if st.button(
                        "Cancel",
                        key=f"kb_cancel_delete_{key}",
                        use_container_width=True,
                    ):
                        st.session_state["pending_single_delete_id"] = None
                        st.rerun()

    st.divider()
    st.caption("Bulk selection:")

    def _toggle_select_all() -> None:
        select_all_val = bool(st.session_state.get("kb_select_all", False))
        for k in doc_keys:
            st.session_state[f"kb_select_{k}"] = select_all_val

    st.checkbox(
        "Select All",
        key="kb_select_all",
        on_change=_toggle_select_all,
    )

    selected_docs: list[IndexedDocumentInfo] = []
    for label, doc in labeled_docs:
        key = _doc_key(doc)
        if st.checkbox(label, key=f"kb_select_{key}"):
            selected_docs.append(doc)

    if st.button(
        "Delete Selected",
        key="kb_bulk_delete_btn",
        disabled=not selected_docs,
        use_container_width=True,
    ):
        st.session_state["pending_bulk_delete_ids"] = tuple(
            doc.document_id for doc in selected_docs if doc.document_id
        )
        st.session_state["pending_single_delete_id"] = None
        st.session_state["pending_clear_all"] = False

    pending_bulk_ids = set(st.session_state.get("pending_bulk_delete_ids", ()))
    if pending_bulk_ids:
        bulk_targets = [d for d in indexed_docs if d.document_id in pending_bulk_ids]
        if bulk_targets:
            target_lines = "\n".join(
                f"- `{d.source}` (`{_doc_short_id(d)}`, {d.chunk_count} chunk(s))"
                for d in bulk_targets
            )
            st.warning(
                f"Delete {len(bulk_targets)} selected document(s)?\n{target_lines}"
            )
            col_b_confirm, col_b_cancel = st.columns(2)
            with col_b_confirm:
                if st.button(
                    "Confirm Delete Selected",
                    key="kb_confirm_bulk_delete",
                    type="primary",
                    use_container_width=True,
                ):
                    outcomes = delete_documents_bulk(
                        bulk_targets,
                        vector_store=vector_store,
                    )
                    st.session_state["last_kb_action_outcomes"] = tuple(
                        (o.success, o.message) for o in outcomes
                    )
                    _clear_kb_selection_state()
                    st.rerun()
            with col_b_cancel:
                if st.button(
                    "Cancel",
                    key="kb_cancel_bulk_delete",
                    use_container_width=True,
                ):
                    st.session_state["pending_bulk_delete_ids"] = ()
                    st.rerun()

    st.divider()
    if st.button(
        "Clear All Documents",
        key="kb_clear_all_btn",
        use_container_width=True,
    ):
        st.session_state["pending_clear_all"] = True
        st.session_state["pending_single_delete_id"] = None
        st.session_state["pending_bulk_delete_ids"] = ()

    if st.session_state.get("pending_clear_all"):
        st.warning(
            f"Clear entire Knowledge Base? This will delete all {len(indexed_docs)} "
            f"document(s) and {total_chunks} chunk(s) while preserving the ChromaDB collection."
        )
        col_c_confirm, col_c_cancel = st.columns(2)
        with col_c_confirm:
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
        with col_c_cancel:
            if st.button(
                "Cancel",
                key="kb_cancel_clear_all",
                use_container_width=True,
            ):
                st.session_state["pending_clear_all"] = False
                st.rerun()


def _render_sidebar(
    *,
    embedder: SentenceTransformerEmbedder,
    vector_store: ChromaVectorStore,
    indexed_docs: tuple[IndexedDocumentInfo, ...],
    total_chunks: int,
) -> tuple[IndexedDocumentInfo, ...]:
    """Render sidebar PDF upload controls, indexing workflow, and KB status."""
    with st.sidebar:
        st.header(APP_TITLE)
        st.caption(f"Version {APP_VERSION} · Grounded RAG")
        st.divider()

        st.subheader("Upload & Index PDFs")
        uploaded_files = st.file_uploader(
            "Select PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
            help="Upload one or more text-based PDFs to index into the persistent ChromaDB knowledge base.",
        )

        index_clicked = st.button(
            "Index Uploaded PDFs",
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
            total_chunks = vector_store.count()

        _render_indexing_outcomes(st.session_state.get("last_indexing_outcomes", ()))

        _render_knowledge_base_management(
            vector_store=vector_store,
            indexed_docs=indexed_docs,
            total_chunks=total_chunks,
        )

    return indexed_docs


def _render_assistant_message(message: dict[str, Any]) -> None:
    """Render an assistant response, distinguishing grounded answers from abstentions."""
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

    with st.expander(f"Sources & Citations ({len(citations)})", expanded=True):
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
    if isinstance(exc, InvalidGenerationRequestError):
        return str(exc)
    if isinstance(exc, InvalidCitationError):
        return (
            "The generated answer failed citation integrity verification and was "
            "rejected. Please try rephrasing your question."
        )
    if isinstance(exc, LLMGenerationError):
        return (
            "Gemini failed to generate a response right now. Please check your "
            "network/API configuration and try again."
        )
    if isinstance(exc, (GenerationError, RetrievalError, EmbeddingError, VectorStoreError)):
        return f"Unable to complete the query: {exc}"
    return "An unexpected error occurred while answering your question."


def main() -> None:
    """Run the ML Compass Streamlit application."""
    configure_page()
    _init_session_state()

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    try:
        embedder = get_embedder()
        vector_store = get_vector_store()
        indexed_docs = vector_store.list_indexed_documents()
        total_chunks = vector_store.count()
    except (EmbeddingError, VectorStoreError) as exc:
        st.error(f"Failed to initialize local knowledge-base backend: {exc}")
        return

    indexed_docs = _render_sidebar(
        embedder=embedder,
        vector_store=vector_store,
        indexed_docs=indexed_docs,
        total_chunks=total_chunks,
    )
    total_chunks = sum(doc.chunk_count for doc in indexed_docs)

    labeled_docs = _build_document_labels(indexed_docs)
    doc_by_label = dict(labeled_docs)
    doc_labels = [label for label, _ in labeled_docs]
    valid_labels = set(doc_labels)

    # Prune deleted/stale document labels from multi-select state
    current_multi = st.session_state.get("retrieval_selected_labels", [])
    pruned_multi = [lbl for lbl in current_multi if lbl in valid_labels]
    if pruned_multi != current_multi:
        st.session_state["retrieval_selected_labels"] = pruned_multi

    scope_options = (
        [ALL_SOURCES_LABEL, SELECTED_DOCS_LABEL, *doc_labels]
        if doc_labels
        else [ALL_SOURCES_LABEL]
    )
    if st.session_state.get("retrieval_scope") not in scope_options:
        st.session_state["retrieval_scope"] = ALL_SOURCES_LABEL

    col_filter, col_clear = st.columns([4, 1], vertical_alignment="bottom")
    with col_filter:
        selected_scope = st.selectbox(
            "Retrieval Scope",
            options=scope_options,
            key="retrieval_scope",
            disabled=(total_chunks == 0),
        )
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
        selected_multi_labels = st.multiselect(
            "Select documents for retrieval",
            options=doc_labels,
            key="retrieval_selected_labels",
            placeholder="Choose one or more indexed documents...",
        )

    is_empty_multi_selection = (
        selected_scope == SELECTED_DOCS_LABEL and len(selected_multi_labels) == 0
    )

    st.caption(
        "Each question is answered independently using dense retrieval over the "
        "selected scope (multi-turn conversation memory is not enabled)."
    )

    if total_chunks == 0:
        st.info(
            "No documents are currently indexed in the knowledge base. "
            "Upload one or more PDF files in the sidebar and click **Index Uploaded PDFs**."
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
                    rag_service = get_rag_service()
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


if __name__ == "__main__":
    main()
