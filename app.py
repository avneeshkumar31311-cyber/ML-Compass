"""Initial Streamlit application foundation for ML Compass."""

import streamlit as st

from src.ml_compass import APP_SUBTITLE, APP_TITLE, APP_VERSION

PLANNED_CAPABILITIES = [
    (
        "Document Ingestion & Indexing",
        [
            "PDF document ingestion and text extraction",
            "Document preprocessing and chunking",
            "Semantic embedding generation and vector storage",
        ],
    ),
    (
        "Retrieval & Grounded Q&A",
        [
            "Hybrid retrieval across indexed technical materials",
            "RAG-based question answering",
            "Source citations linked to indexed documents",
        ],
    ),
    (
        "Study & Evaluation",
        [
            "Interview quiz generation from study materials",
            "RAG evaluation dashboard",
        ],
    ),
]


def configure_page() -> None:
    """Configure Streamlit page metadata and layout."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def render_sidebar() -> None:
    """Render sidebar navigation summary and current foundation status."""
    with st.sidebar:
        st.header(APP_TITLE)
        st.caption(f"Version {APP_VERSION} · Foundation")
        st.divider()
        st.subheader("Knowledge Base")
        st.info("No documents have been indexed yet.")
        st.caption(
            "Document upload, retrieval, and chat workflows are planned for upcoming milestones."
        )


def render_header() -> None:
    """Render the main application title and subtitle."""
    st.title(APP_TITLE)
    st.subheader(APP_SUBTITLE)


def render_welcome_section() -> None:
    """Render the welcome banner and brief project description."""
    with st.container(border=True):
        st.markdown("### Welcome to ML Compass")
        st.write(
            "ML Compass is a foundational workspace for an AI-powered Machine Learning "
            "knowledge assistant built around Retrieval-Augmented Generation (RAG)."
        )
        st.write(
            "Technical learning resources—papers, notes, textbooks, and interview guides—"
            "are often scattered across files. ML Compass is designed to help organize those "
            "materials into a source-grounded assistant for exploring Machine Learning concepts "
            "and preparing for technical interviews."
        )


def render_knowledge_base_status() -> None:
    """Render the current knowledge-base status section."""
    st.markdown("### Knowledge-Base Status")
    col_docs, col_chunks, col_state = st.columns(3)
    col_docs.metric("Indexed Documents", "0")
    col_chunks.metric("Indexed Chunks", "0")
    col_state.metric("Pipeline State", "Foundation Only")

    st.warning(
        "No documents have been indexed yet. PDF ingestion, vector indexing, and "
        "RAG-based querying are not implemented in this initial foundation release."
    )


def render_planned_capabilities() -> None:
    """Render an overview of planned system capabilities."""
    st.markdown("### Planned Capabilities")
    columns = st.columns(len(PLANNED_CAPABILITIES))
    for column, (category, items) in zip(columns, PLANNED_CAPABILITIES):
        with column:
            with st.container(border=True):
                st.markdown(f"**{category}**")
                for item in items:
                    st.markdown(f"- {item}")


def main() -> None:
    """Run the ML Compass Streamlit foundation interface."""
    configure_page()
    render_sidebar()
    render_header()
    render_welcome_section()
    st.divider()
    render_knowledge_base_status()
    st.divider()
    render_planned_capabilities()


if __name__ == "__main__":
    main()
