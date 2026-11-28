"""Initial smoke tests for the ML Compass foundation."""

import importlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"


def _run_app() -> AppTest:
    """Load and execute the Streamlit application using AppTest."""
    assert APP_PATH.is_file(), f"Expected Streamlit entrypoint at {APP_PATH}"
    return AppTest.from_file(str(APP_PATH)).run()


def _markdown_text(app_test: AppTest) -> str:
    """Combine all rendered markdown blocks into a single searchable string."""
    return "\n".join(block.value for block in app_test.markdown)


def test_app_renders_without_unhandled_exceptions() -> None:
    """Verify app.py executes via AppTest without raising exceptions."""
    app_test = _run_app()

    assert not app_test.exception, (
        f"Expected app.py to render cleanly, but raised: "
        f"{[exc.value for exc in app_test.exception]}"
    )


def test_app_displays_title_and_subtitle() -> None:
    """Verify the application displays the ML Compass title and subtitle."""
    app_test = _run_app()

    titles = [item.value for item in app_test.title]
    subheaders = [item.value for item in app_test.subheader]

    assert "ML Compass" in titles, f"Expected 'ML Compass' in titles, got {titles}"
    assert "AI-powered Machine Learning Knowledge Assistant" in subheaders, (
        f"Expected subtitle in subheaders, got {subheaders}"
    )


def test_app_displays_welcome_and_description_content() -> None:
    """Verify the welcome banner and project description appear."""
    app_test = _run_app()
    rendered_markdown = _markdown_text(app_test)

    assert "Welcome to ML Compass" in rendered_markdown, (
        "Expected 'Welcome to ML Compass' heading in rendered markdown"
    )
    assert "Retrieval-Augmented Generation (RAG)" in rendered_markdown, (
        "Expected RAG description in welcome section"
    )
    assert "source-grounded assistant" in rendered_markdown, (
        "Expected source-grounded assistant description in welcome section"
    )


def test_app_displays_knowledge_base_initial_status() -> None:
    """Verify the empty knowledge-base initialization status is displayed."""
    app_test = _run_app()
    rendered_markdown = _markdown_text(app_test)

    metric_values = [metric.value for metric in app_test.metric]
    warning_messages = [warning.value for warning in app_test.warning]
    sidebar_info_messages = [info.value for info in app_test.sidebar.info]

    assert "Knowledge-Base Status" in rendered_markdown, (
        "Expected 'Knowledge-Base Status' section heading"
    )
    assert metric_values.count("0") >= 2, (
        f"Expected zero counts for indexed documents and chunks, got {metric_values}"
    )
    assert "Foundation Only" in metric_values, (
        f"Expected 'Foundation Only' pipeline state metric, got {metric_values}"
    )
    assert any(
        "No documents have been indexed yet." in msg for msg in warning_messages
    ), f"Expected empty index warning message, got {warning_messages}"
    assert any(
        "No documents have been indexed yet." in msg for msg in sidebar_info_messages
    ), f"Expected empty index sidebar info message, got {sidebar_info_messages}"


def test_app_displays_planned_capabilities_overview() -> None:
    """Verify the planned capabilities section and categories appear."""
    app_test = _run_app()
    rendered_markdown = _markdown_text(app_test)

    expected_fragments = [
        "Planned Capabilities",
        "Document Ingestion & Indexing",
        "PDF document ingestion and text extraction",
        "Retrieval & Grounded Q&A",
        "RAG-based question answering",
        "Study & Evaluation",
        "Interview quiz generation from study materials",
    ]
    for fragment in expected_fragments:
        assert fragment in rendered_markdown, (
            f"Expected planned capability text '{fragment}' in rendered output"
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
