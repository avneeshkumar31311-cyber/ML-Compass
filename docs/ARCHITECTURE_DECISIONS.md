# Architecture Decision Records (ADR)

This document tracks key technical and architectural decisions made during the development of **ML Compass**, including alternatives considered and known limitations.

---

## ADR Template

```markdown
## ADR-XXX: [Short Title]

- **Date:** YYYY-MM-DD
- **Status:** Proposed | Accepted | Superseded | Deprecated
- **Context:** What problem or constraint prompted this decision?
- **Decision:** What approach was chosen?
- **Alternatives Considered:** What other options were evaluated?
- **Limitations:** What constraints or known gaps remain?
- **Consequences:** What trade-offs, benefits, or follow-up work result from this decision?
```

---

## ADR-001: Git Hygiene and Modular Project Architecture

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** ML Compass will grow from a minimal Streamlit UI into a multi-stage RAG pipeline (ingestion, chunking, embeddings, vector storage, LLM generation, evaluation). Coupling logic directly inside `app.py` or committing local artifacts/secrets would make testing brittle and risk credential leaks.
- **Decision:**
  - Separate the Streamlit entry point (`app.py`) from the core Python package (`src/ml_compass/`), and keep `src/ml_compass/ingestion/` free of Streamlit or LLM imports.
  - Organize tests in `tests/` (`tests/test_smoke.py` and `tests/unit/ingestion/`), documentation in `docs/`, and local runtime folders in `data/uploads/` and `storage/`.
  - Enforce `.gitignore` exclusions for `.env`, `.env.*` (with `!.env.example`), `.venv/`, `data/uploads/`, and `storage/chroma/`.
- **Alternatives Considered:**
  - **Single-script Streamlit app:** Faster for a tiny demo, but prevents clean unit testing and couples UI reruns to domain logic.
  - **Flat root-level modules:** Harder to scale cleanly once chunking, retrieval, and evaluation packages are added.
- **Limitations:** Running `streamlit run app.py` or `pytest` currently relies on executing from the repository root (unless an editable package config like `pyproject.toml` is added later).
- **Consequences:** Enables fast, headless unit testing of domain modules and clean incremental growth across RAG phases.

---

## ADR-002: Python 3.12.7 with `pyenv` and Project-Local `.venv`

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** macOS ships a system Python that should not be modified globally, and ML/PDF libraries require consistent Python versions and reproducible dependencies across development and testing.
- **Decision:** Pin Python `3.12.7` via `pyenv` (`.python-version`), create a project-local virtual environment (`.venv/`), and lock installed package versions in `requirements.txt` (`streamlit==1.67.0`, `pymupdf==2.2`, `python-dotenv==1.2.4`, `pytest==9.2.0`).
- **Alternatives Considered:**
  - **Global Python / Homebrew `pip install`:** Risks dependency conflicts across projects.
  - **Conda / Poetry / uv:** Capable tools, but standard `pyenv` + `venv` + `requirements.txt` keeps onboarding simple with zero extra toolchain overhead.
- **Limitations:** `requirements.txt` created via `pip freeze` pins transitive packages alongside direct dependencies, so future upgrades require regenerating carefully inside `.venv`.
- **Consequences:** Reproducible local runtime on macOS and clean isolation from system packages.

---

## ADR-003: Select PyMuPDF for Initial PDF Extraction

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Phase 1.1 requires fast, local, page-level text extraction from PDFs without adding new dependencies, while preserving one-indexed page numbers, filename metadata, and explicit detection of encrypted, corrupted, or textless PDFs.
- **Decision:** Use `pymupdf` (`2.2`) inside `src/ml_compass/ingestion/pdf_loader.py` with `filetype="pdf"`, `document.needs_pass`, `document.is_pdf`, and reading-order sorting (`page.get_text("text", sort=True)`), wrapped in a `try...finally: document.close()` block.
- **Alternatives Considered:**
  - **PyMuPDF4LLM:** Produces LLM-friendly Markdown, but introduces formatting assumptions before chunking strategy is designed.
  - **pdfplumber:** Strong for structured table extraction, but slower on large documents and not in the initial minimal dependency set.
  - **Unstructured:** Supports many file types, but brings heavy external dependencies beyond Phase 1.1 scope.
- **Limitations:**
  - Does not perform OCR on scanned/image-only PDFs (`NoExtractableTextError` is raised).
  - Plain text mode (`"text", sort=True`) has not yet been manually validated on complex academic layouts, equations, or multi-column tables (verified via 26 automated ingestion unit tests and a two-page plain-text manual smoke test).
  - Emits 5 non-fatal upstream SWIG `DeprecationWarning`s on Python 3.12 import (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Consequences:** Fast, zero-network ingestion isolated behind a clean interface so another parser can replace PyMuPDF internals later without breaking callers.

---

## ADR-004: Immutable Dataclasses (`frozen=True, slots=True`) for Ingestion Models

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Ingestion outputs (`ExtractedPage` and `PDFIngestionResult`) cross module boundaries into future chunking, indexing, and citation pipelines. Mutable dictionaries or lists risk accidental mutation and schema drift.
- **Decision:** Model ingestion data using `@dataclass(frozen=True, slots=True)` with `tuple` collections (`pages`, `skipped_page_numbers`), filename-only `source`, and `__post_init__` checks in `ExtractedPage` (`page_number >= 1` and non-empty `source`).
- **Alternatives Considered:**
  - **Plain Python `dict`s:** Flexible, but lack static type safety, IDE autocomplete, and immutability guarantees.
  - **Pydantic models:** Rich runtime validation, but adds an extra dependency/abstraction layer unnecessary for internal typed DTOs.
- **Limitations:** JSON serialization requires explicit conversion (e.g., `dataclasses.asdict`) if ingestion results are ever persisted or sent over HTTP.
- **Consequences:** Strong type hints, low memory overhead, guaranteed one-indexed provenance, and immutable data flow into future pipeline stages.

---

## ADR-005: Custom Domain Exception Hierarchy for PDF Ingestion

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Future Streamlit UI and batch ingestion callers need clear, non-technical error messages for user-recoverable file issues (missing file, wrong format, password lock, scanned PDF) without swallowing unexpected Python bugs.
- **Decision:** Define `PDFIngestionError` as the base exception with specific subclasses (`InvalidPDFError`, `EncryptedPDFError`, `NoExtractableTextError`) in `src/ml_compass/ingestion/exceptions.py`. Catch only filesystem validation conditions and PyMuPDF format exceptions (`EmptyFileError`, `FileDataError`), letting unexpected exceptions propagate.
- **Alternatives Considered:**
  - **Returning error codes / `(result, error)` tuples:** Forces every caller to check status flags manually and weakens Pythonic `try/except` control flow.
  - **Catching bare `Exception`:** Risks masking real programming errors (`TypeError`, `AttributeError`) as invalid PDF messages.
- **Limitations:** OS-level `PermissionError` when opening an unreadable `.pdf` is not currently mapped to `InvalidPDFError` and will propagate directly.
- **Consequences:** Callers can catch `PDFIngestionError` for clean UI alerts or handle individual failure cases specifically, while internal bugs remain visible during QA.
