"""Streamlit PDF upload and grounded Q&A interface for ML Compass."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ml_compass import APP_SUBTITLE, APP_TITLE, APP_VERSION
from src.ml_compass.app_services import (
    FileIndexingOutcome,
    UploadedPDF,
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

        st.divider()
        st.subheader("Knowledge Base")
        col_docs, col_chunks = st.columns(2)
        col_docs.metric("Documents", len(indexed_docs))
        col_chunks.metric("Chunks", total_chunks)

        if indexed_docs:
            st.caption("Indexed documents:")
            for label, doc in _build_document_labels(indexed_docs):
                st.markdown(f"- `{label}` ({doc.chunk_count} chunks)")
        else:
            st.info(
                "No documents have been indexed yet. Upload and index PDFs above to get started."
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
    scope_options = [ALL_SOURCES_LABEL, *[label for label, _ in labeled_docs]]

    col_filter, col_clear = st.columns([4, 1], vertical_alignment="bottom")
    with col_filter:
        selected_scope = st.selectbox(
            "Retrieval Scope",
            options=scope_options,
            index=0,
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

    st.caption(
        "Each question is answered independently using dense retrieval over the "
        "selected scope (multi-turn conversation memory is not enabled)."
    )

    if total_chunks == 0:
        st.info(
            "No documents are currently indexed in the knowledge base. "
            "Upload one or more PDF files in the sidebar and click **Index Uploaded PDFs**."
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
        disabled=(total_chunks == 0),
    )

    if question:
        cleaned_question = question.strip()
        if not cleaned_question:
            st.warning("Please enter a non-empty question.")
            return

        selected_doc = (
            None if selected_scope == ALL_SOURCES_LABEL else doc_by_label.get(selected_scope)
        )
        source_filter = (
            selected_doc.source
            if selected_doc is not None and selected_doc.document_id is None
            else None
        )
        document_id_filter = (
            selected_doc.document_id if selected_doc is not None else None
        )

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
                    )
                except Exception as exc:
                    st.error(_format_rag_error(exc))
                else:
                    serialized = _serialize_grounded_answer(
                        result,
                        source_label=selected_scope,
                    )
                    st.session_state["chat_messages"].append(serialized)
                    _render_assistant_message(serialized)


if __name__ == "__main__":
    main()
