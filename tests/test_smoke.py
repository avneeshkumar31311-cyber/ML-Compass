"""Initial smoke tests for the ML Compass application."""

import importlib
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.ml_compass.embeddings as embeddings_pkg
import src.ml_compass.vector_store as vector_store_pkg
from src.ml_compass.vector_store import ChromaVectorStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"


class _SmokeEmbedder:
    """Lightweight stub embedder so smoke tests do not load SentenceTransformers."""


def _run_app_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """Load and execute app.py using an isolated temporary ChromaDB."""
    assert APP_PATH.is_file(), f"Expected Streamlit entrypoint at {APP_PATH}"
    st.cache_resource.clear()
    store = ChromaVectorStore(
        persist_directory=tmp_path / "smoke_chroma",
        collection_name="smoke_chunks",
    )
    monkeypatch.setattr(embeddings_pkg, "SentenceTransformerEmbedder", _SmokeEmbedder)
    monkeypatch.setattr(vector_store_pkg, "ChromaVectorStore", lambda *a, **kw: store)
    return AppTest.from_file(str(APP_PATH)).run()


def test_app_renders_without_unhandled_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify app.py executes via AppTest without raising exceptions."""
    app_test = _run_app_isolated(tmp_path, monkeypatch)

    assert not app_test.exception, (
        f"Expected app.py to render cleanly, but raised: "
        f"{[exc.value for exc in app_test.exception]}"
    )


def test_app_displays_title_and_subtitle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the application displays the ML Compass title and subtitle."""
    app_test = _run_app_isolated(tmp_path, monkeypatch)

    titles = [item.value for item in app_test.title]
    captions = [item.value for item in app_test.caption]

    assert "ML Compass" in titles, f"Expected 'ML Compass' in titles, got {titles}"
    assert any(
        "AI-powered Machine Learning Knowledge Assistant" in c for c in captions
    ), f"Expected subtitle in captions, got {captions}"


def test_app_displays_sidebar_upload_and_kb_empty_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sidebar upload controls and empty knowledge-base status appear."""
    app_test = _run_app_isolated(tmp_path, monkeypatch)

    sidebar_subheaders = [item.value for item in app_test.sidebar.subheader]
    metric_values = [metric.value for metric in app_test.sidebar.metric]
    sidebar_info_messages = [info.value for info in app_test.sidebar.info]

    assert "Upload & Index PDFs" in sidebar_subheaders
    assert "Knowledge Base" in sidebar_subheaders
    assert metric_values.count("0") >= 2
    assert any("No documents have been indexed yet." in msg for msg in sidebar_info_messages)


def test_app_displays_chat_input_and_empty_kb_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify main-area empty-KB guidance and chat input render cleanly."""
    app_test = _run_app_isolated(tmp_path, monkeypatch)

    assert len(app_test.chat_input) == 1
    assert any(
        "No documents are currently indexed" in info.value
        for info in app_test.info
    )


@pytest.mark.parametrize(
    "relative_path",
    [".python-version", "requirements.txt", ".env.example"],
)
def test_project_configuration_files_exist(relative_path: str) -> None:
    """Verify required project configuration files exist and are non-empty."""
    target = PROJECT_ROOT / relative_path

    assert target.is_file(), f"Missing required configuration file: {relative_path}"
    assert target.stat().st_size > 0, (
        f"Configuration file {relative_path} should not be empty"
    )


def test_env_example_defines_expected_template_keys() -> None:
    """Verify .env.example declares expected keys without populated secret values."""
    env_example = PROJECT_ROOT / ".env.example"
    lines = [
        line.strip()
        for line in env_example.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    assert "GEMINI_API_KEY=" in lines, (
        "Expected empty 'GEMINI_API_KEY=' entry in .env.example"
    )
    assert "GEMINI_MODEL=" in lines, (
        "Expected empty 'GEMINI_MODEL=' entry in .env.example"
    )


@pytest.mark.parametrize(
    "module_name",
    ["streamlit", "pymupdf", "dotenv", "pytest"],
)
def test_required_dependencies_can_be_imported(module_name: str) -> None:
    """Verify core project dependencies are importable in the environment."""
    imported = importlib.import_module(module_name)

    assert imported is not None, f"Failed to import required dependency: {module_name}"
