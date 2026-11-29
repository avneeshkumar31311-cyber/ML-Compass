# ML Compass

AI-powered Machine Learning Knowledge Assistant built using Retrieval-Augmented Generation (RAG).

## Project Objective

Build a modular, source-grounded Machine Learning knowledge assistant that enables learners and practitioners to index technical documents, retrieve relevant context accurately, and prepare effectively for ML interviews.

## Problem Statement

Technical learning materials are scattered across documents and resources. ML Compass aims to provide a source-grounded assistant for exploring technical documents and preparing for ML interviews.

## Implementation Status

### Implemented Features (Current State)

- Repository and Python package structure (`app.py`, `src/ml_compass/`, `tests/`, `docs/`, `data/uploads/`, `storage/`)
- **Streamlit PDF Upload & Grounded Q&A UI (`app.py`, `src/ml_compass/app_services.py`)**:
  - Multi-PDF sidebar uploader (`st.file_uploader`), explicit **Index Uploaded PDFs** action with per-file progress and error isolation, and safe temporary-file handling (`tempfile.TemporaryDirectory`) with filename sanitization
  - Persistent **Knowledge Base** status displaying indexed document count, total chunks, and per-document chunk counts directly from ChromaDB
  - Grounded Q&A chat (`st.chat_message`, `st.chat_input`) with **Retrieval Scope** selector (`All indexed documents` or a single disambiguated document version), **Clear Chat** (preserves indexed documents), `[S#]` citation markers, expandable source/page/chunk provenance, and distinct insufficient-context abstention banners
  - `@st.cache_resource` caching for `SentenceTransformerEmbedder`, `ChromaVectorStore`, `DenseRetriever`, `GeminiAnswerGenerator`, and `GroundedRAGService`, plus safe user-facing error mapping (no `GEMINI_API_KEY` exposure)
- Environment variable template (`.env.example`) with `.env` excluded via `.gitignore` (local config uses `GEMINI_MODEL=gemini-3.6-flash`; code fallback `DEFAULT_GEMINI_MODEL` is `gemini-3.8-flash`)
- Structured architecture, decision log, and learning note documentation in `docs/`
- Initial smoke test suite in `tests/test_smoke.py`
- **PDF document ingestion module (`src/ml_compass/ingestion/`)**:
  - File validation (`validate_pdf_file`) for path checks, `.pdf` extension, and non-empty files
  - PyMuPDF-based page extraction (`extract_pdf_pages`) with reading-order sorting, one-indexed page metadata, filename-only `source` tracking, and empty-page skipping
  - Structured immutable dataclasses (`ExtractedPage`, `PDFIngestionResult`) and user-facing exception hierarchy (`PDFIngestionError`, `InvalidPDFError`, `EncryptedPDFError`, `NoExtractableTextError`)
- **Text preprocessing and page-aware chunking module (`src/ml_compass/chunking/`)**:
  - Conservative text normalization (`normalize_text`) preserving case, punctuation, mathematical symbols, and technical terminology
  - Page-isolated character-based chunking (`chunk_pages`) with configurable `chunk_size=1500` and `chunk_overlap=200`, natural boundary preference (paragraph → line → sentence → whitespace → hard cut), and word-aligned overlap starts
  - Immutable `TextChunk` dataclass preserving `source`, one-indexed `page_number`, and per-page one-indexed `chunk_index`
- **Local semantic embeddings module (`src/ml_compass/embeddings/`)**:
  - Lazy-loading `SentenceTransformerEmbedder` using `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384`-dim, normalized `float32` vectors, `512`-token max sequence length, CPU default)
  - Separate document and query encoding (`encode_document` / `encode_query`), sequence-length validation, and model injection for offline unit testing
- **Persistent vector store & document identity (`src/ml_compass/vector_store/`)**:
  - `ChromaVectorStore` backed by ChromaDB `PersistentClient` at `storage/chroma` (collection `ml_compass_chunks`, cosine HNSW space, excluded from Git via `.gitignore`)
  - Deterministic SHA-256 `document_id` (from sanitized filename + PDF bytes) with chunk IDs `{document_id}::p{page_number}::c{chunk_index}`, duplicate-upload skipping (`has_document()`), same-filename distinct-content version coexistence, and partial-upsert rollback (`delete_by_document_id()`)
  - Idempotent in-place legacy metadata migration (`migrate_legacy_documents()`) assigning `legacy:<sha256(source)>` and `is_legacy=True` without deleting or re-embedding existing records, plus `list_indexed_documents()` discovery
- **Dense retrieval service (`src/ml_compass/retrieval/`)**:
  - `DenseRetriever` accepting injected `SentenceTransformerEmbedder` and `ChromaVectorStore` instances (`retrieve(query, *, top_k=5, source=None, document_id=None)`)
  - Embeds queries once via `embed_query()` (with local-first `local_files_only=True` model loading), queries ChromaDB with optional `document_id` or `source` metadata filtering, and returns immutable, one-indexed `RetrievedChunk` results (`id`, `chunk`, `rank`, `distance`, `similarity_score = 1.0 - distance`) with defensive numerical validation
- **Retrieval evaluation framework & controlled benchmark (`src/ml_compass/evaluation/`, `data/evaluation/`, `scripts/`)**:
  - Pure IR metrics (`precision_at_k`, `recall_at_k`, `reciprocal_rank_at_k`, `hit_rate_at_k`, `calculate_retrieval_metrics`) and `RetrievalEvaluator`
  - Controlled synthetic benchmark (`data/evaluation/retrieval_benchmark.json`: `28` chunks, `12` queries across `12` ML topics) runnable via `python -m scripts.run_retrieval_benchmark` using a temporary ChromaDB (`storage/chroma/` untouched)
- **Gemini grounded Q&A & latency optimizations (`src/ml_compass/generation/`, `scripts/run_rag_integration_smoke.py`)**:
  - `GeminiAnswerGenerator` using `google-genai>=3.6.1,<4.0.0` with `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)`, `temperature=0.0`, bounded SDK HTTP retry options (`3` attempts, exponential backoff + jitter on transient codes), and `close()` lifecycle cleanup
  - `GroundedRAGService` orchestrating `DenseRetriever` -> grounded prompt construction -> `GroundedAnswer` with verified `[S1]`, `[S2]` `SourceCitation` mapping, provenance integrity checks, and explicit abstention when context is missing/insufficient
- **Automated & manual verification**:
  - Phases 1–4 are complete, with **364 passed** automated tests (`0` failed, `5` existing non-fatal PyMuPDF/SWIG `DeprecationWarning`s)
  - Manual UI & multi-page verification passed on a local test environment (`gemini-3.6-flash`): PDF indexing (`2–3s` for 25-page and 50-page benchmarks), duplicate re-upload skip, grounded citations & abstention, same-filename isolation, **Clear Chat**, zero-page PDF rejection, and optimized Q&A latency (`~5–6s` normal, `~4–5s` cross-page, down from `~24–31s` prior to `ThinkingLevel.MINIMAL` and `local_files_only=True`; local observations only, not cross-machine guarantees)

### Current Limitations & Planned Features

- **Current Limitations:** Scanned-PDF OCR is unsupported; persistent multi-turn conversational memory, full-document summarization, quiz generation/evaluation, multi-document selection/retrieval, Knowledge Base document deletion UI, and UI redesign are not yet implemented.
- **Planned Roadmap:** Knowledge Base Management (safe single/multiple/all-document deletion), multi-document retrieval, full-document and chapter-wise summarization, quiz generation and evaluation, study notes, conversational memory, professional UI refinement, API usage/quota protection, and retrieval-precision tuning (motivated by a 50-page test where Pages 4/5 and Page 38 were cited while Page 6 held a more direct explanation).
- **Deployment Scope:** Cloud deployment is explicitly **out of scope** for the current interview version; ML Compass is demonstrated locally.

## Technology Stack

### Currently Installed Dependencies

- **Python** `3.12.7` (configured via `pyenv` and `.venv`)
- **Streamlit** `1.67.0` (web UI foundation)
- **PyMuPDF** `2.2` (PDF parsing and text extraction)
- **Sentence Transformers** `6.3.0` (`sentence-transformers/multi-qa-MiniLM-L6-cos-v1` local embeddings)
- **ChromaDB** `1.5.9` (persistent vector store at `storage/chroma`)
- **Google GenAI SDK** `google-genai>=3.6.1,<4.0.0` (installed `3.6.1`, default model `gemini-3.8-flash`)
- **python-dotenv** `1.2.4` (environment configuration)
- **pytest** `9.2.0` (automated test suites)

### Planned Stack Additions

- **Gemini API** (LLM generation)

## Project Structure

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
│           ├── __init__.py
│           ├── dense_retriever.py
│           ├── exceptions.py
│           └── models.py
│       └── evaluation/
│           ├── __init__.py
│           ├── exceptions.py
│           ├── models.py
│           ├── retrieval_evaluator.py
│           └── retrieval_metrics.py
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
│   └── LEARNING_NOTES.md
├── data/
│   ├── evaluation/
│   │   └── retrieval_benchmark.json
│   └── uploads/
├── storage/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Python Environment Setup

1. Ensure Python `3.12.7` is active (via `pyenv`, matching `.python-version`):

   ```bash
   pyenv local 3.12.7
   python --version
   ```

2. Create and activate the virtual environment (if not already created):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create your local environment file from the template and fill in your credentials when needed in later milestones:

   ```bash
   cp .env.example .env
   ```

   > Never commit `.env` or real API keys. `.env` is ignored by `.gitignore`.

## Launching & Verifying the Application

With `.venv` activated, run the Streamlit app:

```bash
streamlit run app.py
```

Verification commands:

```bash
.venv/bin/python -m pytest -ra
.venv/bin/python -m pip check
git diff --check
```
