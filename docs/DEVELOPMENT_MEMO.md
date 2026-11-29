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

## Current Milestone Status — Phase 4 Complete (Streamlit Upload, Document Identity, Grounded Q&A & Latency Optimization)

- **Phase 1 (Ingestion & Chunking):** Completed, tested (`134` tests), committed (`4ae02de`), and pushed to GitHub.
- **Phase 2 (Embeddings & Persistent Vector Store):** Completed, tested (`159` total tests), committed (`cf41153`), and pushed to GitHub.
- **Phase 3 (Retrieval, Evaluation & Gemini Grounded Q&A):** Completed (`3.1` committed `38d2518`; `3.2` committed `d9db182`; `3.3` generation & E2E integration).
- **Phase 4 (Streamlit PDF Upload, Document Identity, Legacy Migration, Grounded Chat & Latency Optimization):** Completed (`app.py`, `src/ml_compass/app_services.py`, `TextChunk.document_id`, `ChromaVectorStore` identity/migration/rollback, `document_id` retrieval filtering, `ThinkingLevel.MINIMAL`, `local_files_only=True` embedding load, and `_legacy_migrated` scan skipping).
- **Automated Testing:** Passed (**364 passed, 0 failed**, `5` existing non-fatal PyMuPDF/SWIG `DeprecationWarning`s):
  - Smoke: `12` | Ingestion: `26` | Chunking: `95` | Embeddings: `13` | Vector store: `13` | Retrieval: `46` | Evaluation: `90` | Generation: `29` | App services (`tests/unit/test_app_services.py`): `25` | Streamlit AppTest (`tests/unit/test_streamlit_app.py`): `5` | Integration (`tests/integration/`): `10` (`6` E2E RAG + `4` ChromaDB identity/migration)
- **Manual UI & Latency Verification (Local Test Environment, `gemini-3.6-flash`):**
  - Verified multi-PDF indexing (`2–3s` for 25-page and 50-page benchmarks), duplicate re-upload skip, grounded Gemini responses with citations/provenance, insufficient-context abstention, same-filename isolation, **Clear Chat** preserving indexed documents, zero-page invalid PDF rejection, and optimized Q&A latency (`~5–6s` normal, `~4–5s` cross-page vs. `~24–31s` prior to `ThinkingLevel.MINIMAL` and `local_files_only=True`; observations from one local environment, not universal guarantees).
  - Noted a 50-page retrieval-precision observation: an answer combined Pages 4 and 5 and cited Page 38 for preprocessing while Page 6 held a more direct explanation (recorded as a future retrieval-precision improvement).
- **Next Milestone:** **Phase 5 — Knowledge Base Management, Multi-Document Retrieval & Study Workflows** (local interview demonstration only; cloud deployment is out of scope).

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
| Streamlit PDF upload & grounded Q&A UI (`app.py`, `src/ml_compass/app_services.py`) | **Implemented, Tested & Manually Verified** | Multi-PDF upload, SHA-256 `document_id`, duplicate skip, KB status, `All` / single-doc scope, Clear Chat, `25` app-service + `5` AppTest tests |
| Smoke test suite (`tests/test_smoke.py`) | **Implemented & Tested** | `12` isolated `AppTest` & config smoke tests passing via `pytest` |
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
| Gemini grounded Q&A & RAG service (`src/ml_compass/generation/`) | **Implemented, Tested & Live-Smoke-Verified** | `GeminiAnswerGenerator` (`gemini-3.8-flash`, SDK retries), `GroundedRAGService`, `GroundedAnswer`, `SourceCitation` (`28` unit tests) |
| Offline & live E2E RAG integration (`scripts/run_rag_integration_smoke.py`, `tests/integration/`) | **Implemented, Tested & Live-Verified** | `6` offline E2E tests (including failure-path cleanup) + live smoke test (`ml_compass_rag_smoke.pdf` -> `[S1]` + abstention) |
| PDF upload UI wiring in `app.py` | **Implemented & Verified** | Replaced foundation shell with functional multi-PDF upload, KB status, and grounded Q&A chat |
| Knowledge Base document deletion UI | **Not Yet Implemented (Planned)** | Safe single, multiple, and all-document deletion controls |
| Multi-document selection & retrieval | **Not Yet Implemented (Planned)** | UI currently supports `All indexed documents` or one selected document |
| Full-document & chapter-wise summarization | **Not Yet Implemented (Planned)** | Scheduled for Phase 5 |
| Hybrid retrieval, reranking & precision tuning | **Not Yet Implemented (Planned)** | Motivated by 50-page test (Pages 4/5 + 38 cited vs. Page 6 direct answer) |
| Multi-turn conversational memory | **Not Yet Implemented (Planned)** | Each question currently runs standalone retrieval |
| OCR for scanned PDFs | **Not Yet Implemented (Planned)** | Scanned PDFs raise `NoExtractableTextError` |
| Quiz generation/evaluation, study notes & API quota protection | **Not Yet Implemented (Planned)** | Scheduled for Phase 5 |
| UI refinement | **Not Yet Implemented (Planned)** | Functional native Streamlit layout complete; visual polish planned |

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
- **Google GenAI SDK:** `google-genai>=3.6.1,<4.0.0` (installed `3.6.1`) — Gemini API client (`gemini-3.8-flash` default) with bounded `HttpRetryOptions`

*(All installed dependencies verified in `.venv` via `python -m pip check` with zero broken requirements.)*

### Planned Additions (Not Yet Installed)

- None currently pending for backend RAG; Streamlit UI integration uses existing `streamlit==1.67.0`.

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
  7. `d9db182` — `feat: add retrieval evaluation and benchmark` (Phase 3.2 committed & pushed)
- **Uncommitted Working Tree (as of this memo):** Phase 3.3 and Phase 4 (`requirements.txt`, `app.py`, `src/ml_compass/app_services.py`, `src/ml_compass/generation/`, `src/ml_compass/chunking/`, `src/ml_compass/embeddings/`, `src/ml_compass/vector_store/`, `src/ml_compass/retrieval/`, `scripts/run_rag_integration_smoke.py`, `tests/`, `README.md`, and `docs/`) await review and commit. `storage/chroma/` and `.env` remain excluded by `.gitignore`.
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
│       ├── app_services.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   ├── models.py
│       │   ├── pdf_loader.py
│       │   └── pdf_validator.py
│       ├── chunking/
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── text_chunker.py
│       │   └── text_preprocessor.py
│       ├── embeddings/
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   └── sentence_transformer.py
│       ├── vector_store/
│       │   ├── __init__.py
│       │   ├── chroma_store.py
│       │   ├── exceptions.py
│       │   └── models.py
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── dense_retriever.py
│       │   ├── exceptions.py
│       │   └── models.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   ├── models.py
│       │   ├── retrieval_evaluator.py
│       │   └── retrieval_metrics.py
│       └── generation/
│           ├── __init__.py
│           ├── exceptions.py
│           ├── gemini_generator.py
│           ├── models.py
│           └── rag_service.py
├── scripts/
│   ├── __init__.py
│   ├── run_rag_integration_smoke.py
│   └── run_retrieval_benchmark.py
├── tests/
│   ├── test_smoke.py
│   ├── integration/
│   │   ├── __init__.py
│   │   ├── test_rag_pipeline.py
│   │   └── test_vector_store_identity.py
│   └── unit/
│       ├── test_app_services.py
│       ├── test_streamlit_app.py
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
│       ├── vector_store/
│       │   ├── __init__.py
│       │   └── test_chroma_store.py
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── test_dense_retriever.py
│       │   ├── test_document_filtering.py
│       │   └── test_models.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── test_models.py
│       │   ├── test_retrieval_benchmark.py
│       │   ├── test_retrieval_evaluator.py
│       │   └── test_retrieval_metrics.py
│       └── generation/
│           ├── __init__.py
│           ├── test_gemini_generator.py
│           ├── test_models.py
│           └── test_rag_service.py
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
│   │   ├── 007-phase-1-1-documentation-update.md
│   │   ├── 008-phase-1-1-documentation-update-v2.md
│   │   ├── 009-phase-1-2-chunking-dev.md
│   │   ├── 010-phase-1-2-chunking-qa.md
│   │   ├── 011-phase-1-2-chunking-fixes.md
│   │   ├── 012-phase-1-final-verification-and-docs.md
│   │   ├── 013-phase-2-embeddings-and-vector-store-dev.md
│   │   ├── 014-phase-2-qa.md
│   │   ├── 015-phase-2-documentation-sync.md
│   │   ├── 016-phase-3-1-dense-retrieval-dev.md
│   │   ├── 017-phase-3-1-dense-retrieval-qa.md
│   │   ├── 018-phase-3-1-documentation-sync.md
│   │   ├── 019-phase-3-2-1-evaluation-framework.md
│   │   ├── 020-phase-3-2-2-benchmark-and-qa.md
│   │   ├── 021-phase-3-2-documentation-sync.md
│   │   ├── 022-phase-3-3-1-gemini-grounded-qa.md
│   │   ├── 023-phase-3-3-2-e2e-rag-integration.md
│   │   ├── 024-phase-3-documentation-sync.md
│   │   ├── 025-phase-4-1-streamlit-ui-and-identity.md
│   │   ├── 026-phase-4-2-qa-and-latency-optimization.md
│   │   └── 027-phase-4-documentation-sync.md
│   └── test-reports/
│       └── phase-1-1-pdf-ingestion-test-report.md
├── data/
│   ├── evaluation/
│   │   └── retrieval_benchmark.json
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
12. **Milestone 3.3.1 — Gemini Grounded Q&A:** Implemented `src/ml_compass/generation/` with validated immutable models (`GroundedAnswer`, `SourceCitation`) enforcing strict `[S#]` citation-marker mapping, provenance matching, duplicate/malformed/out-of-range rejection, and abstention invariants; built `GeminiAnswerGenerator` (with `google-genai>=3.6.1,<4.0.0`, `DEFAULT_GEMINI_MODEL="gemini-3.8-flash"`, bounded `HttpOptions`/`HttpRetryOptions` SDK retries, and `close()` lifecycle cleanup) and `GroundedRAGService`. Added `28` mocked unit tests (no live API calls in `pytest`), and verified citation `[S1]` generation and abstention behavior in a manual live Gemini API smoke check.
13. **Milestone 3.3.2 — End-to-End RAG Integration:** Created `scripts/run_rag_integration_smoke.py` and `tests/integration/test_rag_pipeline.py` connecting synthetic PDF creation (`ml_compass_rag_smoke.pdf`), `extract_pdf_pages()`, `chunk_pages()`, `SentenceTransformerEmbedder`, `ChromaVectorStore`, `DenseRetriever`, `GeminiAnswerGenerator`, and `GroundedRAGService`. Added `6` offline mocked integration tests (including outer `try/finally` failure-path cleanup tests), bringing the full automated regression suite to `322 passed, 0 failed, 5 existing non-fatal warnings`. Separately, executed the live PDF-to-Gemini smoke script (`python -m scripts.run_rag_integration_smoke`, exit code `0`) using a temporary ChromaDB (`tempfile.TemporaryDirectory()`, leaving persistent `storage/chroma/` untouched), resolving grounded citation `[S1]` to `ml_compass_rag_smoke.pdf` page `1`, chunk `1`, and verifying no-context abstention on `nonexistent_document.pdf`.
14. **Milestone 4.1 / 4.1.1 / 4.1.2 — Streamlit UI, Document Identity & Legacy Migration:** Replaced the foundation shell in `app.py` with the functional multi-PDF upload, persistent Knowledge Base status, and grounded Q&A chat interface backed by `src/ml_compass/app_services.py`. Implemented SHA-256 `document_id` generation (`compute_document_id`), duplicate-upload skip (`has_document()`), same-filename version coexistence, safe partial-upsert rollback (`delete_by_document_id()`), `document_id` filtering in `DenseRetriever` and `GroundedRAGService`, and idempotent in-place `migrate_legacy_documents()` (`legacy:<sha256(source)>`, `is_legacy=True`) so legacy and modern same-name documents filter independently.
15. **Milestone 4.2 — Comprehensive Phase 4 QA & Latency Optimization:** Added `25` `app_services` tests, `4` real ChromaDB identity/migration tests, `7` `document_id` filtering tests, `5` `AppTest` UI tests, and updated `12` isolated smoke tests; fixed `GroundedRAGService.answer_question()` backward compatibility when `document_id is None`. Diagnosed `24–31s` Q&A latency via `time.perf_counter()` (finding `701` default Gemini thinking tokens taking `22–30s` and `73.25s` offline HF Hub retries), implemented `ThinkingLevel.MINIMAL`, `local_files_only=True` embedding load, and `_legacy_migrated` scan skipping, bringing automated tests to `364 passed, 0 failed, 5 warnings` and local manual Q&A latency to `~5–6s` (`2–3s` for 25/50-page indexing, `4–5s` cross-page answers).

---

## 9. Actual Architecture

The codebase implements a complete local RAG application with a Streamlit upload/chat UI, layered backend packages, and a separate offline evaluation harness:

1. **Presentation (`app.py`, `src/ml_compass/app_services.py`):** Functional Streamlit UI providing sidebar multi-PDF upload, persistent Knowledge Base metrics/document list, **Retrieval Scope** selector (`All indexed documents` or single disambiguated document), `st.chat_message` / `st.chat_input` Q&A, **Clear Chat**, `@st.cache_resource` resource caching, and pure-Python upload sanitization/SHA-256 identity/rollback orchestration in `app_services.py`.
2. **Ingestion (`src/ml_compass/ingestion/`):** Pure Python PDF validation (`validate_pdf_file`) and PyMuPDF text extraction (`extract_pdf_pages`) producing immutable `PDFIngestionResult` and one-indexed `ExtractedPage` records or raising `PDFIngestionError` subclasses.
3. **Chunking (`src/ml_compass/chunking/`):** Standard-library-only conservative text normalization (`normalize_text`) and page-aware `TextChunk` creation (`chunk_pages`) preserving `source`, `page_number`, `chunk_index`, and optional `document_id`.
4. **Embeddings (`src/ml_compass/embeddings/`):** Lazy-loaded `SentenceTransformerEmbedder` (`multi-qa-MiniLM-L6-cos-v1`) trying `local_files_only=True` first to avoid HuggingFace Hub network delays and generating normalized `384`-dimensional `float32` embeddings with sequence-length guards.
5. **Vector Storage (`src/ml_compass/vector_store/`):** `ChromaVectorStore` managing persistent vector indexing (`storage/chroma/`, cosine HNSW space, `{document_id}::p{page}::c{chunk}` IDs, idempotent in-place `migrate_legacy_documents()` with `_legacy_migrated` guard, `list_indexed_documents()`, `has_document()`, `delete_by_document_id()`, and `close()` lifecycle cleanup).
6. **Retrieval (`src/ml_compass/retrieval/`):** `DenseRetriever` performing top-K semantic retrieval over `ChromaVectorStore` with optional `document_id` and `source` metadata filtering into `RetrievedChunk` records.
7. **Evaluation (`src/ml_compass/evaluation/`):** `RetrievalEvaluator` and pure IR retrieval metrics (`precision_at_k`, `recall_at_k`, `reciprocal_rank_at_k`, `hit_rate_at_k`); this is an offline evaluation component, not a mandatory runtime stage.
8. **Generation & Orchestration (`src/ml_compass/generation/`):** `GroundedRAGService` and `GeminiAnswerGenerator` (`ThinkingLevel.MINIMAL`, `temperature=0.0`, bounded `HttpRetryOptions`) producing grounded `GroundedAnswer` responses with strict `[S#]` citation provenance validation and insufficient-context abstention.

**Runtime Data Flow:**
- **Indexing:** `PDF upload -> sanitize_pdf_filename -> compute_document_id (SHA-256) -> duplicate check (has_document) -> tempfile -> Ingestion -> Chunking -> Embeddings -> ChromaDB (with delete_by_document_id rollback on partial upsert failure)`
- **Q&A:** `Question (+ optional document_id/source scope) -> DenseRetriever -> GroundedRAGService -> GeminiAnswerGenerator (ThinkingLevel.MINIMAL) -> GroundedAnswer with citations or abstention`

**Offline Evaluation Workflow (Separate from Runtime Q&A):**
- `data/evaluation/retrieval_benchmark.json -> scripts/run_retrieval_benchmark.py -> RetrievalEvaluator -> DenseRetriever -> RetrievalEvaluationReport` (measured against a temporary ChromaDB without modifying `storage/chroma/`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full module diagram and data flow.

---

## 10. Module Responsibilities

- `app.py`: Streamlit PDF upload, Knowledge Base status, **Retrieval Scope** selector, grounded Q&A chat (`st.chat_message` / `st.chat_input`), **Clear Chat**, `@st.cache_resource` resource caching, and user-safe error handling (`_format_rag_error`).
- `src/ml_compass/__init__.py`: Application constants (`APP_TITLE`, `APP_SUBTITLE`, `APP_VERSION`).
- `src/ml_compass/app_services.py`: Pure-Python upload indexing orchestration (`UploadedPDF`, `FileIndexingOutcome`, `sanitize_pdf_filename`, `compute_document_id`, `index_pdf_bytes`, `index_uploaded_pdfs`) with duplicate skip, `tempfile.TemporaryDirectory` cleanup, per-file isolation, and `delete_by_document_id()` partial-upsert rollback.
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
- `src/ml_compass/embeddings/sentence_transformer.py`: Lazy-loading `SentenceTransformerEmbedder` (`multi-qa-MiniLM-L6-cos-v1`, 384-dim, normalized `float32`, `local_files_only=True` local-first load with fallback, tokenizer sequence-length guard, `get_embedding_dimension()`).
- `src/ml_compass/embeddings/__init__.py`: Public embedding API exports.
- `src/ml_compass/vector_store/exceptions.py`: Storage exception hierarchy (`VectorStoreError`, `CollectionCompatibilityError`, `InvalidVectorError`).
- `src/ml_compass/vector_store/models.py`: Immutable `VectorSearchResult(id, chunk, distance)` and `IndexedDocumentInfo(source, document_id, chunk_count, is_legacy)` dataclasses.
- `src/ml_compass/vector_store/chroma_store.py`: `ChromaVectorStore` (`PersistentClient`, `storage/chroma`, `ml_compass_chunks`, cosine HNSW space, `{document_id}::p{page}::c{chunk}` IDs, `upsert_chunks`, `search`, `count`, `has_document`, `list_indexed_documents`, `migrate_legacy_documents`, `get_source_chunk_counts`, `delete_by_document_id`, `delete_by_source`, `close`, compatibility validation).
- `src/ml_compass/vector_store/__init__.py`: Public vector-store API exports.
- `src/ml_compass/retrieval/exceptions.py`: Retrieval exception hierarchy (`RetrievalError`, `InvalidRetrievalRequestError`).
- `src/ml_compass/retrieval/models.py`: Immutable `RetrievedChunk(chunk_id, chunk, distance, similarity, rank)` dataclass with 1-indexed rank, finite distance, and `[0.0, 1.0]` similarity invariants.
- `src/ml_compass/retrieval/dense_retriever.py`: `DenseRetriever` orchestrating query validation, `SentenceTransformerEmbedder.embed_query()`, `ChromaVectorStore.search()`, optional `document_id` and `source` filtering, distance-to-similarity conversion, and ranked `RetrievedChunk` assembly.
- `src/ml_compass/retrieval/__init__.py`: Public retrieval API exports.
- `src/ml_compass/evaluation/exceptions.py`: Evaluation exception hierarchy (`EvaluationError`, `InvalidEvaluationRequestError`).
- `src/ml_compass/evaluation/models.py`: Immutable `EvaluationQuery`, `RetrievalMetrics`, `QueryEvaluationResult`, and `RetrievalEvaluationReport` dataclasses.
- `src/ml_compass/evaluation/retrieval_metrics.py`: Pure IR metric functions (`precision_at_k`, `recall_at_k`, `reciprocal_rank_at_k`, `hit_rate_at_k`, `calculate_retrieval_metrics`).
- `src/ml_compass/evaluation/retrieval_evaluator.py`: Offline `RetrievalEvaluator` harness executing `DenseRetriever` across `EvaluationQuery` sets and aggregating macro-averaged metrics (separate from runtime RAG orchestration).
- `src/ml_compass/evaluation/__init__.py`: Public evaluation API exports.
- `src/ml_compass/generation/exceptions.py`: Generation exception hierarchy (`GenerationError`, `MissingConfigurationError`, `InvalidGenerationRequestError`, `InvalidCitationError`, `LLMGenerationError`).
- `src/ml_compass/generation/models.py`: Immutable `SourceCitation` and `GroundedAnswer` dataclasses enforcing `[S#]` marker-to-`retrieved_chunks` provenance integrity, duplicate/malformed/out-of-range rejection, and abstention invariants.
- `src/ml_compass/generation/gemini_generator.py`: `GeminiAnswerGenerator` (`DEFAULT_GEMINI_MODEL="gemini-3.8-flash"`, lazy `google.genai` import, `HttpOptions`/`HttpRetryOptions` bounded retries, `python-dotenv` config, `build_context_prompt()`, citation parsing, and `close()` lifecycle cleanup).
- `src/ml_compass/generation/rag_service.py`: `GroundedRAGService` coordinating `DenseRetriever.retrieve()` and `GeminiAnswerGenerator.generate_answer()` (with empty-context abstention short-circuiting).
- `src/ml_compass/generation/__init__.py`: Public generation API exports.
- `scripts/run_retrieval_benchmark.py`: CLI benchmark runner (`load_and_validate_benchmark()`, `run_benchmark()`) that loads `data/evaluation/retrieval_benchmark.json`, indexes into a temporary ChromaDB (`tempfile.TemporaryDirectory()`), evaluates `K=3` and `K=5` via `RetrievalEvaluator`, and guarantees store cleanup.
- `scripts/run_rag_integration_smoke.py`: Manual live E2E backend smoke script (`run_rag_smoke_test()`) creating a synthetic one-page PDF (`ml_compass_rag_smoke.pdf`), running ingestion, chunking, embedding, temporary ChromaDB indexing, dense retrieval, live Gemini grounded generation + `[S1]` verification, and nonexistent-source abstention with outer `try/finally` cleanup (no UI integration).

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
- **Uncommitted Changes:** Phase 3.3 and Phase 4 (`requirements.txt`, `app.py`, `src/ml_compass/app_services.py`, `src/ml_compass/generation/`, `src/ml_compass/chunking/`, `src/ml_compass/embeddings/`, `src/ml_compass/vector_store/`, `src/ml_compass/retrieval/`, `scripts/run_rag_integration_smoke.py`, `tests/`, `README.md`, and `docs/`) remain uncommitted in the local working tree pending user review. Phases 1 (`4ae02de`), 2 (`cf41153`), 3.1 (`38d2518`), and 3.2 (`d9db182`) are committed and pushed to GitHub.

---

## 13. Future Roadmap

1. **Phase 1 — Ingestion & Chunking (COMPLETED):** PDF validation, PyMuPDF extraction, conservative text normalization, and page-aware chunking (`134` tests, `4ae02de`).
2. **Phase 2 — Embeddings & Vector Store (COMPLETED):** `SentenceTransformerEmbedder` (`multi-qa-MiniLM-L6-cos-v1`, `384`-dim) and persistent `ChromaVectorStore` (`storage/chroma/`, `159` tests, `cf41153`).
3. **Phase 3 — Retrieval, Evaluation & Grounded Q&A (COMPLETED):**
   - **3.1 Dense Retrieval:** `DenseRetriever`, `RetrievedChunk`, `198` tests (`38d2518`).
   - **3.2 Retrieval Evaluation & Controlled Benchmark:** `src/ml_compass/evaluation/`, `28`-chunk / `12`-query benchmark, `288` tests (`d9db182`).
   - **3.3 Gemini Grounded Q&A & Backend Integration:** `src/ml_compass/generation/`, `scripts/run_rag_integration_smoke.py`, `322/322` tests passing, and live Gemini `gemini-3.8-flash` smoke test passed.
4. **Phase 4 — Streamlit Interactive UI, Document Identity & Latency Optimization (COMPLETED):** Multi-PDF upload, SHA-256 `document_id`, duplicate skip, legacy metadata migration, `document_id` filtering, grounded Q&A chat, `ThinkingLevel.MINIMAL` + `local_files_only=True` latency optimizations (`364/364` tests passing, manually verified).
5. **Phase 5 — Knowledge Base Management, Multi-Doc Retrieval & Study Workflows (PLANNED):**
   - Safe single, multiple, and all-document deletion UI in Knowledge Base Management.
   - Multi-document selection and retrieval.
   - Retrieval-precision tuning (motivated by 50-page test where Pages 4/5 and Page 38 were cited while Page 6 held a more direct explanation).
   - Full-document and chapter-wise summarization, quiz generation and evaluation, study notes, conversational memory, professional UI refinement, and API usage/quota protection.
   - *Note: Cloud deployment is explicitly out of scope for the current interview version (local demonstration only).*

---

## 14. Interview Preparation Strategy

1. **Ground Every Answer in Code:** Practice explaining why `validate_pdf_file` and `extract_pdf_pages` are separated, why `ExtractedPage`, `TextChunk`, `RetrievedChunk`, `EvaluationQuery`, `SourceCitation`, and `GroundedAnswer` are `frozen=True`, how `_align_overlap_start()` prevents mid-word overlap splits, why `SentenceTransformerEmbedder` loads lazily with `local_files_only=True` first, how `ChromaVectorStore` enforces compatibility and performs in-place `migrate_legacy_documents()`, how `compute_document_id()` and `delete_by_document_id()` protect same-name versions and partial upserts, how `GroundedAnswer` verifies `[S#]` marker provenance, and how `ThinkingLevel.MINIMAL` eliminated `701` default thinking tokens to cut local Q&A latency from `~24–31s` to `~5–6s`.
2. **Distinguish Implemented vs. Planned Honestly:** Be explicit in interviews about what is already built and tested (end-to-end local Streamlit PDF upload, SHA-256 document identity, ChromaDB, dense retrieval, evaluation, Gemini grounded Q&A & citations, `364` tests + manual multi-page verification) versus what is planned (KB deletion UI, multi-document retrieval, summarization, quizzes, study notes, conversational memory, UI refinement, quota protection; local demo only, no cloud deployment).
3. **Use the Question Bank:** Drill the tiered questions (Basic -> Intermediate -> Advanced -> Debugging) in [INTERVIEW_QUESTION_BANK.md](INTERVIEW_QUESTION_BANK.md) and review trade-offs in [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md).
