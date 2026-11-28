# ML Compass — Master Development Memo

Permanent engineering, architecture, testing, and interview-readiness record for **ML Compass**.

## Documentation Index

- [Architecture Overview](ARCHITECTURE.md)
- [Architecture Decision Records (ADRs)](ARCHITECTURE_DECISIONS.md)
- [Learning Notes](LEARNING_NOTES.md)
- [Prompt Log](PROMPT_LOG.md) and [Prompt Archive](prompts/README.md)
- [Test Log](TEST_LOG.md) and [Phase 1.1 Test Report](test-reports/phase-1-1-pdf-ingestion-test-report.md)
- [Interview Question Bank](INTERVIEW_QUESTION_BANK.md)
- [Project README](../README.md)

---

## Current Milestone Status — Phase 1 Complete (1.1 PDF Ingestion & 1.2 Text Preprocessing & Chunking)

- **Phase 1.1 (PDF Ingestion):** Completed, tested (`26` ingestion unit tests), committed (`5bd1823`), and pushed to GitHub (`origin/main`).
- **Phase 1.2 (Text Preprocessing & Chunking):** Completed (`src/ml_compass/chunking/`), with two targeted production fixes applied (window-relative split-position calculation and word-aligned overlap starts).
- **Automated Chunking Testing:** Passed (`95 passed, 5 warnings` in `0.13s` via `.venv/bin/python -m pytest -v tests/unit/chunking/`: `22` in `test_models.py`, `24` in `test_text_preprocessor.py`, `49` in `test_text_chunker.py`).
- **Full Regression Testing:** Passed (`134 passed, 5 warnings, 0 failures` in `0.66s` via `.venv/bin/python -m pytest -v`: `13` smoke + `26` ingestion + `95` chunking).
- **Manual End-to-End Integration Test (PDF -> Chunks):** Passed (`ml_compass_phase1_integration.pdf`, `2` pages extracted via `extract_pdf_pages()` -> `4` chunks via `chunk_pages(chunk_size=180, chunk_overlap=30)`, `2` chunks per page, per-page `chunk_index` reset, temporary directory cleaned up).
- **Known Warnings:** Five non-fatal PyMuPDF/SWIG `DeprecationWarning`s on Python 3.12 import.
- **Explicit Scope Boundaries:** OCR for scanned PDFs and complex real-world PDF layouts are **not** supported or verified; embeddings, ChromaDB, retrieval, Gemini Q&A, and UI upload/chat remain **planned**.

---

## 1. Project Overview

**ML Compass** is an AI-powered Machine Learning knowledge assistant built around **Retrieval-Augmented Generation (RAG)**. Its goal is to let users ingest technical ML documents (notes, papers, textbooks, interview prep guides) and explore them through source-grounded question answering, citations, and interview quizzes.

---

## 2. Problem Statement and Objectives

- **Problem Statement:** Technical Machine Learning learning materials are scattered across local PDFs, lecture notes, papers, and study guides, making fast revision, cross-referencing, and interview preparation inefficient.
- **Primary Objective:** Build a modular, testable, source-grounded RAG assistant that:
  1. Validates and extracts clean, page-attributed text from local PDFs.
  2. Chunks, embeds, and indexes knowledge locally.
  3. Retrieves relevant context accurately with citations.
  4. Supports ML interview preparation (Q&A, quizzes, and evaluation).

---

## 3. Current Features vs. Future Features

| Capability | Status | Details |
| :--- | :--- | :--- |
| Git & GitHub repository setup | **Implemented** | Local repo + `origin` at `avneeshkumar31311-cyber/ML-Compass` |
| Python 3.12.7 + `.venv` environment | **Implemented** | Configured via `pyenv` (`.python-version`) and `requirements.txt` |
| Streamlit foundation UI (`app.py`) | **Implemented & Tested** | Title, subtitle, welcome banner, empty KB status, planned capabilities |
| Smoke test suite (`tests/test_smoke.py`) | **Implemented & Tested** | 13 tests passing via `pytest` + Streamlit `AppTest` |
| PDF ingestion (`src/ml_compass/ingestion/`) | **Implemented, Tested & Manually Verified** | Validation, PyMuPDF extraction, dataclasses, custom exceptions |
| Ingestion unit tests (`tests/unit/ingestion/`) | **Implemented & Tested** | 26 tests passing (`13` PDF loader + `13` PDF validator) using `tmp_path` and PyMuPDF fixtures |
| Text preprocessing & chunking (`src/ml_compass/chunking/`) | **Implemented, Tested & Manually Verified** | Conservative `normalize_text()`, page-isolated `chunk_pages()`, `TextChunk` dataclass, word-aligned overlap |
| Chunking unit tests (`tests/unit/chunking/`) | **Implemented & Tested** | 95 tests passing (`22` models + `24` preprocessor + `49` chunker) |
| PDF upload UI wiring in `app.py` | **Not Yet Implemented (Planned)** | `app.py` does not expose `st.file_uploader` yet |
| Embeddings (`Sentence Transformers`) | **Not Yet Implemented (Planned)** | Not installed in `.venv` yet |
| Vector store (`ChromaDB`) | **Not Yet Implemented (Planned)** | Not installed in `.venv` yet; `storage/` is currently empty |
| Hybrid retrieval | **Not Yet Implemented (Planned)** | Dense + lexical/hybrid ranking |
| Gemini RAG Q&A & citations | **Not Yet Implemented (Planned)** | `.env.example` defines keys, no API client implemented yet |
| OCR for scanned PDFs | **Not Yet Implemented (Planned)** | Scanned PDFs raise `NoExtractableTextError` |
| Interview quiz & RAG evaluation dashboard | **Not Yet Implemented (Planned)** | Scheduled for later phases |

---

## 4. Technology Stack

### Currently Installed Direct Dependencies (`requirements.txt`)

- **Python:** `3.12.7`
- **Streamlit:** `1.67.0` — Web UI foundation and `AppTest` smoke testing
- **PyMuPDF:** `2.2` — Local PDF parsing and page-level text extraction
- **python-dotenv:** `1.2.4` — Environment variable loading support
- **pytest:** `9.2.0` — Automated unit and smoke testing

### Planned Additions (Not Yet Installed)

- **Sentence Transformers** — Local dense text embeddings
- **ChromaDB** — Persistent local vector database (`storage/`)
- **Gemini API** — Grounded answer and quiz generation

---

## 5. Development Environment

- **Operating System:** macOS
- **Python Version Manager:** `pyenv` pinned via `.python-version` (`3.12.7`)
- **Virtual Environment:** `.venv/` (excluded from Git via `.gitignore`)
- **AI Coding Environment:** Antigravity
- **Version Control:** Git + GitHub (`avneeshkumar31311-cyber/ML-Compass`)
- **Secrets Hygiene:** `.env` and `.env.*` excluded in `.gitignore` (`!.env.example` tracked)

---

## 6. Git Workflow

- **Default Branch:** `main`
- **Committed History Observed in `git log`:**
  1. `0a987a8` — `chore: initialize ML Compass repository` (`.gitignore`, initial `README.md`)
  2. `c2dc779` — `chore: configure Python development environment` (`.python-version`, `requirements.txt`, `.env.example`, `app.py`, `src/__init__.py`, `src/ml_compass/__init__.py`, `tests/test_smoke.py`, initial `docs/` templates, updated `README.md`)
  3. `5bd1823` — `feat: add PDF ingestion pipeline and project documentation` (Phase 1.1 `src/ml_compass/ingestion/`, `tests/unit/ingestion/`, updated `README.md`, and `docs/`)
- **Uncommitted Working Tree (as of this memo):** Phase 1.2 chunking (`src/ml_compass/chunking/`), chunking unit tests (`tests/unit/chunking/`), updated `README.md`, and Phase 1.2 `docs/` updates/archived prompts await review and commit.
- **Branching/Commit Discipline:** Changes are implemented in clean phases (Dev -> Automated QA -> Manual Verification -> Documentation) without committing unverified secrets, `.venv`, uploads, or test artifacts.

---

## 7. Project Folder Structure

```text
ML-Compass/
├── app.py
├── src/
│   ├── __init__.py
│   └── ml_compass/
│       ├── __init__.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   ├── models.py
│       │   ├── pdf_loader.py
│       │   └── pdf_validator.py
│       └── chunking/
│           ├── __init__.py
│           ├── models.py
│           ├── text_chunker.py
│           └── text_preprocessor.py
├── tests/
│   ├── test_smoke.py
│   └── unit/
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── test_pdf_loader.py
│       │   └── test_pdf_validator.py
│       └── chunking/
│           ├── __init__.py
│           ├── test_models.py
│           ├── test_text_chunker.py
│           └── test_text_preprocessor.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ARCHITECTURE_DECISIONS.md
│   ├── DEVELOPMENT_MEMO.md
│   ├── INTERVIEW_QUESTION_BANK.md
│   ├── LEARNING_NOTES.md
│   ├── PROMPT_LOG.md
│   ├── TEST_LOG.md
│   ├── prompts/
│   │   ├── README.md
│   │   ├── 001-foundation-setup.md
│   │   ├── 002-initial-smoke-tests.md
│   │   ├── 003-phase-1-1-pdf-ingestion-dev.md
│   │   ├── 004-phase-1-1-pdf-ingestion-qa.md
│   │   ├── 005-phase-1-1-manual-verification.md
│   │   ├── 006-documentation-memo-init.md
│   │   └── 007-phase-1-1-documentation-update.md
│   └── test-reports/
│       └── phase-1-1-pdf-ingestion-test-report.md
├── data/
│   └── uploads/
├── storage/
├── .env.example
├── .gitignore
├── .python-version
├── README.md
└── requirements.txt
```

---

## 8. Development Timeline

1. **Milestone 0 — Git Initialization:** Initialized local Git repo on `main`, configured Git identity, created `.gitignore` and initial `README.md`, committed `0a987a8`.
2. **Milestone 0.1 — GitHub Connection:** Created `avneeshkumar31311-cyber/ML-Compass`, connected `origin`, resolved cached GitHub credentials, and pushed `main`.
3. **Milestone 0.2 — Python Environment:** Configured Python `3.12.7` via `pyenv`, created `.venv`, installed Streamlit `1.67.0`, PyMuPDF `2.2`, python-dotenv `1.2.4`, pytest `9.2.0`, froze `requirements.txt`, committed `c2dc779`.
4. **Milestone 0.3 — Application Foundation:** Built `app.py`, `src/ml_compass/`, `.env.example`, `data/uploads/`, `storage/`, updated `README.md`, and initialized doc templates.
5. **Milestone 0.4 — Smoke Testing:** Baseline `pytest` collected 0 tests; created `tests/test_smoke.py`; verified 13 passed, 0 failed (`0.48s`, 5 PyMuPDF/SWIG deprecation warnings).
6. **Milestone 1.1 — PDF Ingestion:** Implemented `src/ml_compass/ingestion/`; added 26 unit tests (`13` PDF loader + `13` PDF validator); verified full 39-test suite passing (`0.58s` via `python -m pytest -v` and `0.52s` via `python -m pytest -ra`, with 5 non-fatal PyMuPDF/SWIG deprecation warnings); performed manual two-page PDF smoke test (`ml_compass_smoke_sample.pdf`) with clean temporary artifact removal.
7. **Documentation Milestones (Phase 1.1):** Initialized `DEVELOPMENT_MEMO.md`, `PROMPT_LOG.md`, `TEST_LOG.md`, `INTERVIEW_QUESTION_BANK.md`, archived prompts `001`–`008` in `docs/prompts/`, created [phase-1-1-pdf-ingestion-test-report.md](test-reports/phase-1-1-pdf-ingestion-test-report.md), and committed Phase 1.1 in `5bd1823`.
8. **Milestone 1.2 — Text Preprocessing & Chunking:** Implemented `src/ml_compass/chunking/` (`models.py`, `text_preprocessor.py`, `text_chunker.py`, `__init__.py`); added 95 unit tests (`22` models + `24` preprocessor + `49` chunker). During QA and manual verification, two defects in `_split_text()` were discovered and fixed:
   - *Defect 1 (Window-relative split search):* `_find_split_position(text, end - start)` previously searched from index `0` of the full text instead of `text[start:end]`, causing mid-token splits (`Z03` / `1`) on subsequent chunks. Fixed by slicing `window = text[start:end]`.
   - *Defect 2 (Mid-word overlap start):* `end - chunk_overlap` previously landed mid-word (e.g., `odel` instead of `model`). Fixed by adding `_align_overlap_start()` to step back to a complete word start when possible while strictly enforcing `chunk_size` and forward progress.
   - Verified full 134-test regression suite (`134 passed, 5 warnings` in `0.66s`) and manual two-page PDF-to-chunks integration (`2` pages -> `4` chunks).

---

## 9. Actual Architecture

The codebase currently follows a strict layered separation:

1. **Presentation Layer (`app.py`):** Renders the Streamlit landing UI (`ML Compass`) using constants from `src/ml_compass/__init__.py`. Contains no file uploaders, chat state, vector database code, or LLM calls.
2. **Domain Ingestion Layer (`src/ml_compass/ingestion/`):** Pure Python package with zero dependencies on Streamlit or LLM SDKs. Transforms a local `str | Path` PDF into an immutable `PDFIngestionResult` containing one-indexed `ExtractedPage` records or raises a clear `PDFIngestionError` subclass.
3. **Domain Chunking Layer (`src/ml_compass/chunking/`):** Pure Python (standard library only) package accepting `Iterable[ExtractedPage]`, normalizing text conservatively, and producing immutable `TextChunk` records per page with preserved `source`, `page_number`, and per-page `chunk_index`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full module diagram and data flow.

---

## 10. Module Responsibilities

- `app.py`: Streamlit page setup, sidebar KB status summary, welcome banner, metrics (`0` indexed docs/chunks, `Foundation Only`), and planned capabilities grid.
- `src/ml_compass/__init__.py`: Application constants (`APP_TITLE`, `APP_SUBTITLE`, `APP_VERSION`).
- `src/ml_compass/ingestion/exceptions.py`: User-facing exception hierarchy (`PDFIngestionError`, `InvalidPDFError`, `EncryptedPDFError`, `NoExtractableTextError`).
- `src/ml_compass/ingestion/models.py`: Immutable dataclasses `ExtractedPage` and `PDFIngestionResult`.
- `src/ml_compass/ingestion/pdf_validator.py`: Filesystem pre-checks (`validate_pdf_file`) for type, non-empty string, `~` expansion, existence, regular file, `.pdf` suffix, and non-zero size.
- `src/ml_compass/ingestion/pdf_loader.py`: PyMuPDF-based PDF integrity verification, encryption check, zero-page guard, reading-order text extraction (`sort=True`), whitespace normalization, empty-page tracking, and guaranteed resource cleanup.
- `src/ml_compass/ingestion/__init__.py`: Clean public API surface (`__all__`).
- `src/ml_compass/chunking/models.py`: Immutable `TextChunk` dataclass (`text`, `source`, `page_number`, `chunk_index`) with non-empty and one-indexed invariants.
- `src/ml_compass/chunking/text_preprocessor.py`: Conservative `normalize_text()` (line endings, Unicode horizontal spaces, per-line whitespace, blank-line collapsing, preserving case/math/technical terms).
- `src/ml_compass/chunking/text_chunker.py`: Page-isolated `chunk_pages()` (`chunk_size=1500`, `chunk_overlap=200`), natural boundary splitting, word-aligned overlap starts (`_align_overlap_start`), and configuration validation.
- `src/ml_compass/chunking/__init__.py`: Clean public API surface (`TextChunk`, `normalize_text`, `chunk_pages`).

---

## 11. Development and Testing Methodology

- **Phase-Gated Workflow:** Each feature phase separates **Development** (no test execution or premature commits), **Automated QA** (writing isolated unit tests with `tmp_path` and programmatic fixtures, running targeted + full regression suites), **Manual Verification** (end-to-end smoke check of public APIs), and **Documentation Sync**.
- **Test Isolation:** Unit tests avoid `data/uploads/`, `storage/`, network calls, and API keys by creating temporary PDFs via PyMuPDF inside pytest's `tmp_path`.

---

## 12. Known Issues and Limitations

- **No OCR Support:** Image-only / scanned PDFs contain no embedded text stream and raise `NoExtractableTextError`.
- **No Password Decryption:** Password-protected PDFs (`document.needs_pass`) raise `EncryptedPDFError`.
- **Unverified Complex Layouts:** Real-world multi-column papers, mathematical formulas, and dense tables have not yet been manually verified (only programmatic PyMuPDF fixtures were tested).
- **Mid-Stream Page Corruption & File Permissions:** `load_page` `FileDataError` handling and OS-level `PermissionError` on unreadable `.pdf` files are not yet exercised by dedicated unit tests.
- **Upstream PyMuPDF/SWIG Warnings:** Python 3.12 emits 5 non-fatal `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`) when importing `pymupdf`.
- **Uncommitted Changes:** Phase 1.2 (`src/ml_compass/chunking/`, `tests/unit/chunking/`), updated `README.md`, and Phase 1.2 `docs/` updates remain uncommitted in the local working tree pending user review. Phase 1.1 is committed (`5bd1823`) and pushed to `origin/main`.

---

## 13. Future Roadmap

1. **Phase 1 — Ingestion & Chunking (COMPLETED):** PDF validation, PyMuPDF extraction, conservative text normalization, and page-aware chunking (`134/134` tests passing).
2. **Phase 2 — Embeddings & Vector Store (NEXT):** Generate embeddings with Sentence Transformers and persist `TextChunk` vectors + metadata in ChromaDB (`storage/`).
3. **Phase 3 — Hybrid Retrieval & Grounded Q&A:** Integrate Gemini API (`GEMINI_API_KEY`, `GEMINI_MODEL`) with source-cited RAG responses.
4. **Phase 4 — Streamlit Interactive UI:** Wire PDF upload (`data/uploads/`), KB indexing status, and grounded Q&A chat into `app.py`.
5. **Phase 5 — Study & Evaluation Workflows:** Add interview quiz generation and RAG evaluation metrics.

---

## 14. Interview Preparation Strategy

1. **Ground Every Answer in Code:** Practice explaining why `validate_pdf_file` and `extract_pdf_pages` are separated, why `ExtractedPage` and `TextChunk` are `frozen=True` with one-indexed pages, how `try...finally` guarantees `document.close()`, and how `_align_overlap_start()` prevents mid-word overlap splits.
2. **Distinguish Implemented vs. Planned Honestly:** Be explicit in interviews about what is already built and tested (foundation UI + PDF ingestion + text preprocessing & chunking, 134 tests: 13 smoke + 26 ingestion + 95 chunking) versus what is planned (embeddings, ChromaDB, hybrid retrieval, Gemini RAG).
3. **Use the Question Bank:** Drill the tiered questions (Basic -> Intermediate -> Advanced -> Debugging) in [INTERVIEW_QUESTION_BANK.md](INTERVIEW_QUESTION_BANK.md) and review trade-offs in [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md).
