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

## Current Milestone Status — Phase 3.2 Complete (Retrieval Evaluation & Controlled Benchmark)

- **Phase 1 (Ingestion & Chunking):** Completed, tested (`134` tests), committed (`4ae02de`), and pushed to GitHub.
- **Phase 2 (Embeddings & Persistent Vector Store):** Completed, tested (`159` total tests), committed (`cf41153`), and pushed to GitHub.
- **Phase 3.1 (Dense Retrieval Service):** Completed, tested (`198` total tests), committed (`38d2518`), and pushed to GitHub.
- **Phase 3.2 (Retrieval Evaluation Framework & Controlled Benchmark):** Implementation, QA, and real-model benchmark execution completed (`src/ml_compass/evaluation/`, `data/evaluation/retrieval_benchmark.json`, `scripts/run_retrieval_benchmark.py`). *Note: Phase 3 overall is not yet complete; Phase 3.3 (Gemini grounded Q&A & citations) is upcoming.*
- **Automated Testing:** Passed (**288 passed, 0 failed**, `5` existing non-fatal PyMuPDF/SWIG `DeprecationWarning`s):
  - Smoke tests: `13` | Ingestion: `26` | Chunking: `95` | Embeddings: `12` | Vector store: `13` | Retrieval: `39`
  - Evaluation (`tests/unit/evaluation/`): `90` (`75` framework tests + `15` benchmark QA tests)
- **Real Benchmark Execution (`python -m scripts.run_retrieval_benchmark`, exit code `0`, temporary ChromaDB):**
  - `K=3`: `Precision@3=0.3333`, `Recall@3=1.0000`, `MRR@3=1.0000`, `Hit Rate@3=1.0000`
  - `K=5`: `Precision@5=0.2000`, `Recall@5=1.0000`, `MRR@5=1.0000`, `Hit Rate@5=1.0000`
  - All `12` queries retrieved their single labelled relevant chunk at rank `1`; Precision decreases with `K` because each query has one relevant chunk. *Controlled synthetic development benchmark only, not representative real-world evidence.*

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
| Embeddings (`src/ml_compass/embeddings/`) | **Implemented, Tested & Smoke-Verified** | Lazy-loading `SentenceTransformerEmbedder` (`multi-qa-MiniLM-L6-cos-v1`, 384-dim, normalized `float32`) |
| Embedding unit tests (`tests/unit/embeddings/`) | **Implemented & Tested** | 12 tests passing using fake/injected model (no download) |
| Persistent vector store (`src/ml_compass/vector_store/`) | **Implemented, Tested & Integration-Verified** | `ChromaVectorStore` (`PersistentClient`, `storage/chroma`, `cosine`, `ml_compass_chunks`) |
| Vector store unit/integration tests (`tests/unit/vector_store/`) | **Implemented & Tested** | 13 tests passing using `tmp_path`-backed ChromaDB |
| Dense retrieval service (`src/ml_compass/retrieval/`) | **Implemented, Tested & Smoke-Verified** | `DenseRetriever`, `RetrievedChunk` (defensive numeric validation), `RetrievalError` |
| Retrieval unit/integration tests (`tests/unit/retrieval/`) | **Implemented & Tested** | 39 tests passing (`24` model validation + `15` retriever/ChromaDB tests) |
| Retrieval evaluation framework (`src/ml_compass/evaluation/`) | **Implemented & Tested** | `Precision@K`, `Recall@K`, `MRR@K`, `Hit Rate@K`, `RetrievalEvaluator` (`75` framework tests) |
| Controlled ML benchmark & runner (`data/evaluation/`, `scripts/`) | **Implemented, Tested & Executed** | `28` synthetic chunks, `12` queries, `15` benchmark QA tests (`90` eval tests total), temp ChromaDB |
| PDF upload UI wiring in `app.py` | **Not Yet Implemented (Planned)** | `app.py` does not expose `st.file_uploader` yet |
| Gemini RAG Q&A & citations (Phase 3.3) | **Not Yet Implemented (Planned)** | `.env.example` defines keys, no API client implemented yet |
| Hybrid retrieval & reranking | **Not Yet Implemented (Planned)** | Dense + lexical/hybrid ranking and reranking |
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
- **Sentence Transformers:** `6.3.0` — Local dense text embeddings (`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`, 384-dim)
- **ChromaDB:** `1.5.9` — Persistent local vector database (`PersistentClient` at `storage/chroma/`)

*(All installed dependencies verified in `.venv` via `python -m pip check` with zero broken requirements.)*

### Planned Additions (Not Yet Installed)

- **Gemini API** — Grounded answer and quiz generation (`GEMINI_API_KEY` in `.env.example`)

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
  3. `5bd1823` — `feat: add PDF ingestion pipeline and project documentation`
  4. `4ae02de` — `feat: complete Phase 1 PDF ingestion and chunking`
  5. `cf41153` — `feat: add embeddings and persistent vector store` (Phase 2 committed & pushed)
  6. `38d2518` — `feat: add dense retrieval service` (Phase 3.1 committed & pushed)
- **Uncommitted Working Tree (as of this memo):** Phase 3.2 evaluation (`src/ml_compass/evaluation/`), controlled benchmark (`data/evaluation/retrieval_benchmark.json`, `scripts/run_retrieval_benchmark.py`), evaluation & benchmark tests (`tests/unit/evaluation/`), and Phase 3.2 `docs/`/`README.md` updates await review and commit. `storage/chroma/` remains excluded by `.gitignore`.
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
│       ├── embeddings/
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   └── sentence_transformer.py
│       └── vector_store/
│           ├── __init__.py
│           ├── chroma_store.py
│           ├── exceptions.py
│           └── models.py
│       └── retrieval/
│           ├── __init__.py
│           ├── dense_retriever.py
│           ├── exceptions.py
│           └── models.py
├── tests/
│   ├── test_smoke.py
│   └── unit/
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── test_pdf_loader.py
│       │   └── test_pdf_validator.py
│       ├── chunking/
│       │   ├── __init__.py
│       │   ├── test_models.py
│       │   ├── test_text_chunker.py
│       │   └── test_text_preprocessor.py
│       ├── embeddings/
│       │   ├── __init__.py
│       │   └── test_sentence_transformer.py
│       └── vector_store/
│           ├── __init__.py
│           └── test_chroma_store.py
│       └── retrieval/
│           ├── __init__.py
│           ├── test_dense_retriever.py
│           └── test_models.py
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
9. **Milestone 2 — Embeddings & Persistent Vector Store:** Added `sentence-transformers==6.3.0` and `chromadb==1.5.9` to `requirements.txt` (verified via `python -m pip check`); implemented `src/ml_compass/embeddings/` (`SentenceTransformerEmbedder`, custom exceptions, `get_embedding_dimension()`) and `src/ml_compass/vector_store/` (`ChromaVectorStore`, `VectorSearchResult`, custom exceptions); added `25` unit/integration tests (`12` embeddings + `13` vector store); verified `159 passed, 0 failed`, real-model smoke test, manual 4-chunk ChromaDB persistence test, and committed in `cf41153`.
10. **Milestone 3.1 — Dense Retrieval Service:** Implemented `src/ml_compass/retrieval/` (`DenseRetriever`, `RetrievedChunk`), hardened `RetrievedChunk.__post_init__()`, added `39` tests, verified `198 passed, 0 failed`, and committed in `38d2518`.
11. **Milestone 3.2 — Retrieval Evaluation & Controlled Benchmark:** Implemented `src/ml_compass/evaluation/` (`75` framework tests), created `data/evaluation/retrieval_benchmark.json` (`28` chunks, `12` queries) and `scripts/run_retrieval_benchmark.py` (`15` QA tests), fixed loader validation/duplicate/CLI path issues, verified `288 passed, 0 failed`, and ran the real benchmark (`K=3` & `K=5`, exit code `0`).

---

## 9. Actual Architecture

The codebase currently follows a strict four-part layered separation:

1. **Presentation Layer (`app.py`):** Renders the Streamlit landing UI (`ML Compass`) using constants from `src/ml_compass/__init__.py`. Contains no file uploaders, chat state, vector database code, or LLM calls.
2. **Domain Ingestion Layer (`src/ml_compass/ingestion/`):** Pure Python package with zero dependencies on Streamlit or LLM SDKs. Transforms a local `str | Path` PDF into an immutable `PDFIngestionResult` containing one-indexed `ExtractedPage` records or raises a clear `PDFIngestionError` subclass.
3. **Domain Chunking Layer (`src/ml_compass/chunking/`):** Pure Python (standard library only) package accepting `Iterable[ExtractedPage]`, normalizing text conservatively, and producing immutable `TextChunk` records per page with preserved `source`, `page_number`, and per-page `chunk_index`.
4. **Embeddings & Vector Storage Layers (`src/ml_compass/embeddings/`, `src/ml_compass/vector_store/`):** Lazy-loading `SentenceTransformerEmbedder` produces normalized `float32` vectors; `ChromaVectorStore` persists `TextChunk` documents, metadata, and external embeddings in `storage/chroma/` with deterministic IDs and cosine similarity search.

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
- `src/ml_compass/embeddings/exceptions.py`: Embedding exception hierarchy (`EmbeddingError`, `ModelLoadError`, `InputTooLongError`, `InvalidEmbeddingError`).
- `src/ml_compass/embeddings/sentence_transformer.py`: Lazy-loading `SentenceTransformerEmbedder` (`multi-qa-MiniLM-L6-cos-v1`, 384-dim, normalized `float32`, tokenizer sequence-length guard, `get_embedding_dimension()`).
- `src/ml_compass/embeddings/__init__.py`: Public embedding API exports.
- `src/ml_compass/vector_store/exceptions.py`: Storage exception hierarchy (`VectorStoreError`, `CollectionCompatibilityError`, `InvalidVectorError`).
- `src/ml_compass/vector_store/models.py`: Immutable `VectorSearchResult(id, chunk, distance)` dataclass.
- `src/ml_compass/vector_store/chroma_store.py`: `ChromaVectorStore` (`PersistentClient`, `storage/chroma`, `ml_compass_chunks`, cosine HNSW space, deterministic IDs, `upsert_chunks`, `search`, `count`, `delete_by_source`, `close`, compatibility validation).
- `src/ml_compass/vector_store/__init__.py`: Public vector-store API exports.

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
- **Uncommitted Changes:** Phase 3.2 (`src/ml_compass/evaluation/`, `data/evaluation/`, `scripts/`, `tests/unit/evaluation/`, updated `README.md`, and Phase 3.2 `docs/` updates) remains uncommitted in the local working tree pending user review. Phases 1 (`4ae02de`), 2 (`cf41153`), and 3.1 (`38d2518`) are committed and pushed to GitHub.

---

## 13. Future Roadmap

1. **Phase 1 — Ingestion & Chunking (COMPLETED):** PDF validation, PyMuPDF extraction, conservative text normalization, and page-aware chunking (`134` tests, `4ae02de`).
2. **Phase 2 — Embeddings & Vector Store (COMPLETED):** `SentenceTransformerEmbedder` (`multi-qa-MiniLM-L6-cos-v1`, `384`-dim) and persistent `ChromaVectorStore` (`storage/chroma/`, `159` tests, `cf41153`).
3. **Phase 3.1 — Dense Retrieval Service (COMPLETED):** `DenseRetriever`, `RetrievedChunk`, `198` tests (`38d2518`).
4. **Phase 3.2 — Retrieval Evaluation & Controlled Benchmark (COMPLETED):** `src/ml_compass/evaluation/`, `28`-chunk / `12`-query benchmark, `288/288` tests passing, real benchmark `Recall@3=1.0000`, `MRR@3=1.0000`.
5. **Phase 3.3 — Gemini Grounded Q&A & Citations (UPCOMING):** Integrate Gemini API (`GEMINI_API_KEY`, `GEMINI_MODEL`) with source/page-cited RAG responses (Phase 3 overall remains in progress).
6. **Phase 4 — Streamlit Interactive UI:** Wire PDF upload (`data/uploads/`), KB indexing status, and grounded Q&A chat into `app.py`.
7. **Phase 5 — Study & Evaluation Workflows:** Add interview quiz generation, hybrid retrieval/reranking if needed, and end-to-end RAG evaluation metrics.

---

## 14. Interview Preparation Strategy

1. **Ground Every Answer in Code:** Practice explaining why `validate_pdf_file` and `extract_pdf_pages` are separated, why `ExtractedPage`, `TextChunk`, `RetrievedChunk`, and `EvaluationQuery` are `frozen=True`, how `_align_overlap_start()` prevents mid-word overlap splits, why `SentenceTransformerEmbedder` loads lazily, how `ChromaVectorStore` enforces compatibility, how `DenseRetriever` + `RetrievedChunk` validate scores, and why `Precision@K` divides by `K` even when fewer results are returned or when `K=5` vs `K=3` on single-relevant-chunk queries.
2. **Distinguish Implemented vs. Planned Honestly:** Be explicit in interviews about what is already built and tested (foundation UI + PDF ingestion + chunking + embeddings + ChromaDB + dense retrieval + retrieval evaluation & controlled benchmark, 288 tests) versus what is planned (Gemini RAG Q&A & citations in Phase 3.3, real-world corpus evaluation, hybrid retrieval/reranking, Streamlit upload/chat UI, quiz workflows).
3. **Use the Question Bank:** Drill the tiered questions (Basic -> Intermediate -> Advanced -> Debugging) in [INTERVIEW_QUESTION_BANK.md](INTERVIEW_QUESTION_BANK.md) and review trade-offs in [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md).
