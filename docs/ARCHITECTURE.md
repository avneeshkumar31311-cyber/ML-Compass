# Architecture Overview

> **Status Summary:**
> - **Implemented & Tested:** Streamlit PDF Upload & Grounded Q&A UI (`app.py`, `src/ml_compass/app_services.py`, `tests/test_smoke.py` [12 tests], `tests/unit/test_app_services.py` [25 tests], `tests/unit/test_streamlit_app.py` [5 tests]), PDF Document Ingestion (`src/ml_compass/ingestion/` [26 tests]), Text Preprocessing & Chunking (`src/ml_compass/chunking/` [95 tests]), Local Embeddings (`src/ml_compass/embeddings/` [13 tests]), Persistent Vector Store & Document Identity (`src/ml_compass/vector_store/` [13 unit + 4 identity/migration integration tests]), Dense Retrieval Service (`src/ml_compass/retrieval/` [46 tests]), Retrieval Evaluation Framework & Controlled Benchmark (`src/ml_compass/evaluation/` [90 tests]), Gemini Grounded Q&A & RAG Orchestration (`src/ml_compass/generation/` [29 tests]), and Offline RAG Integration (`tests/integration/test_rag_pipeline.py` [6 tests]). Full regression suite: `364 passed, 0 failed` (`5` non-fatal PyMuPDF/SWIG `DeprecationWarning`s).
> - **Manually Verified:** Phase 1–3 backend checks plus Phase 4 local Streamlit UI (`gemini-3.6-flash`): multi-PDF indexing (`2–3s` for 25-page and 50-page benchmarks), duplicate re-upload skip, grounded citations & abstention, same-filename isolation, **Clear Chat**, zero-page PDF rejection, and optimized Q&A latency (`~5–6s` normal, `~4–5s` cross-page vs. `~24–31s` pre-optimization; local environment observations only).
> - **Not Supported / Unverified:** OCR for scanned PDFs, persistent multi-turn conversational memory, multi-document selection/retrieval, Knowledge Base document deletion UI, full-document/chapter-wise summarization, quiz generation/evaluation, and representative real-world retrieval tuning (in one 50-page test, the answer combined Pages 4–5 and cited Page 38 while Page 6 held a more direct explanation).
> - **Planned (Not Yet Implemented):** Knowledge Base Management (safe single/multiple/all-document deletion), multi-document retrieval, full-document & chapter-wise summarization, quiz generation & evaluation, study notes, conversational memory, professional UI refinement, and API usage/quota protection. Cloud deployment is **out of scope** (local demonstration only).
> - **Detailed Verification Record:** [TEST_LOG.md](TEST_LOG.md) and [phase-1-1-pdf-ingestion-test-report.md](test-reports/phase-1-1-pdf-ingestion-test-report.md)

---

## 1. System Purpose

ML Compass is an AI-powered Machine Learning Knowledge Assistant built around Retrieval-Augmented Generation (RAG) to help learners explore technical ML materials with source-grounded citations and prepare for technical interviews.

---

## 2. Project Structure (Current Repository State)

```text
ML-Compass/
├── app.py                              # Implemented & Tested (Streamlit PDF upload, KB status & Q&A UI)
├── src/
│   ├── __init__.py
│   └── ml_compass/
│       ├── __init__.py                 # Implemented (APP_TITLE, APP_SUBTITLE, APP_VERSION)
│       ├── app_services.py             # Implemented & Tested (PDF upload sanitization, SHA-256 ID, indexing & rollback)
│       ├── ingestion/                  # Implemented, Tested & Manually Verified
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   ├── models.py
│       │   ├── pdf_loader.py
│       │   └── pdf_validator.py
│       ├── chunking/                   # Implemented, Tested & Manually Verified
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── text_chunker.py
│       │   └── text_preprocessor.py
│       ├── embeddings/                 # Implemented, Tested & Smoke-Verified
│       │   ├── __init__.py
│       │   ├── exceptions.py
│       │   └── sentence_transformer.py
│       ├── vector_store/               # Implemented, Tested & Integration-Verified
│       │   ├── __init__.py
│       │   ├── chroma_store.py
│       │   ├── exceptions.py
│       │   └── models.py
│       ├── retrieval/                  # Implemented, Tested & Smoke-Verified
│       │   ├── __init__.py
│       │   ├── dense_retriever.py
│       │   ├── exceptions.py
│       │   └── models.py
│       └── evaluation/                 # Implemented, Tested & Benchmark-Verified
│           ├── __init__.py
│           ├── exceptions.py
│           ├── models.py
│           ├── retrieval_evaluator.py
│           └── retrieval_metrics.py
│       └── generation/                 # Implemented, Tested & Live-Smoke-Verified
│           ├── __init__.py
│           ├── exceptions.py
│           ├── gemini_generator.py
│           ├── models.py
│           └── rag_service.py
├── scripts/
│   ├── __init__.py
│   ├── run_rag_integration_smoke.py  # Live E2E RAG smoke script (temp PDF & ChromaDB)
│   └── run_retrieval_benchmark.py      # Controlled benchmark runner (temp ChromaDB)
├── tests/
│   ├── test_smoke.py                   # 12 isolated AppTest & config smoke tests
│   ├── integration/                    # 6 E2E RAG + 4 ChromaDB identity/migration tests
│   │   ├── __init__.py
│   │   ├── test_rag_pipeline.py
│   │   └── test_vector_store_identity.py
│   └── unit/
│       ├── test_app_services.py        # 25 upload/identity/rollback unit tests
│       ├── test_streamlit_app.py       # 5 Streamlit AppTest UI & state tests
│       ├── ingestion/                  # 26 ingestion unit tests
│       │   ├── __init__.py
│       │   ├── test_pdf_loader.py
│       │   └── test_pdf_validator.py
│       ├── chunking/                   # 95 chunking unit tests
│       │   ├── __init__.py
│       │   ├── test_models.py
│       │   ├── test_text_chunker.py
│       │   └── test_text_preprocessor.py
│       ├── embeddings/                 # 13 embedding unit tests (fake/injected model)
│       │   ├── __init__.py
│       │   └── test_sentence_transformer.py
│       ├── vector_store/               # 13 vector store tests (tmp_path ChromaDB)
│       │   ├── __init__.py
│       │   └── test_chroma_store.py
│       ├── retrieval/                  # 46 retrieval unit & document-filtering tests
│       │   ├── __init__.py
│       │   ├── test_dense_retriever.py
│       │   ├── test_document_filtering.py
│       │   └── test_models.py
│       ├── evaluation/                 # 90 evaluation & benchmark tests (75 framework + 15 benchmark)
│       │   ├── __init__.py
│       │   ├── test_models.py
│       │   ├── test_retrieval_benchmark.py
│       │   ├── test_retrieval_evaluator.py
│       │   └── test_retrieval_metrics.py
│       └── generation/                 # 29 generation unit tests (fake/mocked Gemini client)
│           ├── __init__.py
│           ├── test_gemini_generator.py
│           ├── test_models.py
│           └── test_rag_service.py
├── docs/                               # Architecture, ADRs, memo, logs, interview bank
├── data/
│   ├── evaluation/
│   │   └── retrieval_benchmark.json    # 28 synthetic ML chunks, 12 labeled queries
│   └── uploads/                        # Reserved for future PDF uploads (git-ignored)
├── storage/                            # Reserved for future vector index persistence
├── .env.example
├── .gitignore
├── .python-version
├── README.md
└── requirements.txt
```

---

## 3. Implemented Components

### 3.1 Presentation Shell (`app.py`) — *Implemented & Tested*

- Renders the `ML Compass` page title, subtitle (`AI-powered Machine Learning Knowledge Assistant`), welcome section, zeroed Knowledge-Base Status metrics (`0` docs, `0` chunks, `Foundation Only`), and planned capabilities overview.
- Intentionally decoupled from `src/ml_compass/ingestion/`: no file uploaders, chat widgets, or AI API calls are wired yet.

### 3.2 PDF Document Ingestion (`src/ml_compass/ingestion/`) — *Implemented, Tested & Manually Verified*

A standalone Python package with zero dependencies on Streamlit or LLM providers.

#### Module Inputs and Outputs

| Function | Input | Output | Primary Responsibility |
| :--- | :--- | :--- | :--- |
| `validate_pdf_file(file_path)` | `str \| Path` | `Path` | Expands `~`, checks path type, non-empty string, existence, regular file, `.pdf` suffix (case-insensitive), and non-zero byte size |
| `extract_pdf_pages(file_path)` | `str \| Path` | `PDFIngestionResult` | Calls `validate_pdf_file`, opens PDF via PyMuPDF (`filetype="pdf"`), validates PDF integrity/encryption/page count, extracts reading-order text, skips blank pages, closes handle |

Public symbols exported via `src/ml_compass/ingestion/__init__.py`:
`extract_pdf_pages`, `validate_pdf_file`, `ExtractedPage`, `PDFIngestionResult`, `PDFIngestionError`, `InvalidPDFError`, `EncryptedPDFError`, `NoExtractableTextError`.

#### Data Models (`models.py`)

- **`ExtractedPage`** (`@dataclass(frozen=True, slots=True)`):
  - `text: str` — Cleaned page text (outer whitespace stripped, internal line breaks preserved).
  - `source: str` — Original filename only (`validated_path.name`), never an absolute filesystem path.
  - `page_number: int` — One-indexed page number (`>= 1`, enforced in `__post_init__`).
- **`PDFIngestionResult`** (`@dataclass(frozen=True, slots=True)`):
  - `source: str` — Original filename.
  - `total_pages: int` — Total page count reported by PyMuPDF.
  - `pages: tuple[ExtractedPage, ...]` — Non-empty extracted pages in document order.
  - `skipped_page_numbers: tuple[int, ...]` — One-indexed page numbers skipped because they yielded no extractable text.

#### Exception Handling (`exceptions.py`)

```text
Exception
└── PDFIngestionError
    ├── InvalidPDFError         # Missing path, directory, wrong extension, 0-byte, corrupted/non-PDF, 0 pages
    ├── EncryptedPDFError       # Password-protected PDF (document.needs_pass)
    └── NoExtractableTextError  # All pages blank or image-only (explicitly notes OCR is unsupported)
```

Unexpected programming errors (e.g., `TypeError`, `AttributeError`) are not caught or masked as `PDFIngestionError`, and `document.close()` is guaranteed via `try...finally`.

#### PDF Ingestion Pipeline Flow

```text
file_path (str | Path)
   │
   ▼
validate_pdf_file(file_path)
   ├─ invalid type / empty / missing / directory / non-.pdf / 0 bytes ──▶ InvalidPDFError
   ▼
pymupdf.open(validated_path, filetype="pdf")
   ├─ EmptyFileError / FileDataError ──▶ InvalidPDFError
   ▼
try ... finally: document.close()
   ├─ document.needs_pass ──▶ EncryptedPDFError
   ├─ not document.is_pdf or page_count == 0 ──▶ InvalidPDFError
   ▼
for page_index in range(total_pages)  # page_number = page_index + 1
   ├─ page.get_text("text", sort=True) + _clean_page_text()
   ├─ empty text ──▶ append page_number to skipped_page_numbers
   ├─ non-empty  ──▶ append ExtractedPage(text, source, page_number)
   ▼
if not extracted_pages ──▶ NoExtractableTextError (OCR not currently supported)
   ▼
return PDFIngestionResult(source, total_pages, tuple(pages), tuple(skipped_page_numbers))
```

### 3.3 Text Preprocessing & Page-Aware Chunking (`src/ml_compass/chunking/`) — *Implemented, Tested & Manually Verified*

A standalone Python package using standard-library modules only, decoupled from Streamlit, PyMuPDF, embedding models, vector stores, and LLMs.

#### Public Interface (`__init__.py`)

| Symbol | Type / Signature | Primary Responsibility |
| :--- | :--- | :--- |
| `normalize_text(text)` | `(str) -> str` | Conservatively normalizes CRLF/CR to LF, Unicode horizontal spaces, per-line tabs/spaces, excessive blank lines (`3+` -> `\n\n`), and outer whitespace while preserving case, math symbols, hyphens, and technical terms |
| `chunk_pages(pages, *, chunk_size=1500, chunk_overlap=200)` | `(Iterable[ExtractedPage], ...) -> tuple[TextChunk, ...]` | Validates config (`chunk_size > 0`, `0 <= chunk_overlap < chunk_size`), normalizes and chunks each page independently, aligns overlap starts to word boundaries, and returns an immutable tuple |
| `TextChunk` | `@dataclass(frozen=True, slots=True)` | Holds `text: str`, `source: str`, `page_number: int` (`>= 1`), and `chunk_index: int` (`>= 1`, reset per page) |

#### End-to-End Phase 1 Pipeline Flow

```text
PDF validation (validate_pdf_file)
   │
   ▼
PDF extraction (extract_pdf_pages) ──▶ PDFIngestionResult.pages (ExtractedPage)
   │
   ▼
Text normalization (normalize_text) ──▶ skip blank pages
   │
   ▼
Page-aware chunking (chunk_pages)
   ├─ window = text[start:end] (len <= chunk_size)
   ├─ natural split preference: \n\n -> \n -> ". " / "! " / "? " -> " " -> hard cut
   ├─ word-aligned overlap start (_align_overlap_start when chunk_overlap > 0)
   └─ per-page chunk_index starting at 1; never merges across pages
   │
   ▼
Structured TextChunk output (tuple[TextChunk, ...])
```

### 3.4 Local Embeddings (`src/ml_compass/embeddings/`) — *Implemented, Tested & Smoke-Verified*

- **`SentenceTransformerEmbedder`** (`sentence_transformer.py`): Lazily imports `sentence_transformers` (`6.3.0`) and loads `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384` dimensions, `512` max word-piece sequence length, `cpu` default) only on first encoding call; tries `local_files_only=True` first to avoid HuggingFace Hub network round-trips/retry delays when cached locally, falling back to default loading if uncached; supports `model=` injection for offline unit tests.
- **Methods:** `embed_documents(texts) -> np.ndarray` (via `encode_document()`) and `embed_query(text) -> np.ndarray` (via `encode_query()`), both returning normalized `float32` arrays with `show_progress_bar=False`.
- **Validation & Exceptions (`exceptions.py`):** Uses `get_embedding_dimension()` and `model.tokenizer` to enforce non-empty strings, sequence length limits (`InputTooLongError`), expected shapes, and finite values (`InvalidEmbeddingError`), plus chained load errors (`ModelLoadError`) under `EmbeddingError`.

### 3.5 Persistent Vector Store & Document Identity (`src/ml_compass/vector_store/`) — *Implemented, Tested & Integration-Verified*

- **`ChromaVectorStore`** (`chroma_store.py`): Uses `chromadb.PersistentClient(path=...)` (`1.5.9`) persisting to `storage/chroma/` (git-ignored) and collection `ml_compass_chunks` with `"hnsw:space": "cosine"` and `embedding_function=None` (external embeddings only).
- **Deterministic IDs & Metadata:** When `TextChunk.document_id` is present, upserts with chunk ID `{document_id}::p{page_number}::c{chunk_index}` and metadata `{"source", "page_number", "chunk_index", "document_id"}`; legacy/non-`document_id` callers use `{source}::p{page_number}::c{chunk_index}`.
- **Idempotent Legacy Migration & Discovery:** `migrate_legacy_documents()` inspects chunks missing `"document_id"` and updates their metadata in-place (`collection.update()`) with deterministic `legacy:<sha256(source)>` and `is_legacy=True` while preserving existing chunk IDs, text, embeddings, and page/chunk provenance. `list_indexed_documents()` returns `tuple[IndexedDocumentInfo, ...]` (skipping redundant migration scans via `_legacy_migrated` unless new `document_id=None` chunks are inserted).
- **Compatibility & Operations:** Validates `embedding_model_name`, `embedding_dimension`, and `cosine` space (`CollectionCompatibilityError`); supports `upsert_chunks()`, `search()`, `count()`, `has_document()`, `get_source_chunk_counts()`, `delete_by_document_id()`, `delete_by_source()`, and non-destructive `close()`.

### 3.6 Dense Retrieval Service (`src/ml_compass/retrieval/`) — *Implemented, Tested & Smoke-Verified*

- **`DenseRetriever`** (`dense_retriever.py`): Accepts injected `SentenceTransformerEmbedder` and `ChromaVectorStore` instances and exposes `retrieve(query, *, top_k=5, source=None, document_id=None) -> tuple[RetrievedChunk, ...]`.
- **Query Flow:** Validates `query`, `top_k`, optional `source`, and optional `document_id` -> embeds via `embedder.embed_query(query)` -> builds ChromaDB `where` filter (`{"document_id": document_id}`, `{"source": source}`, or `{"$and": [{"source": source}, {"document_id": document_id}]}`) -> queries `vector_store.search()` -> preserves ChromaDB ranking and `TextChunk` provenance -> returns immutable `tuple[RetrievedChunk, ...]`.
- **`RetrievedChunk` & Score Semantics** (`models.py`): Immutable `@dataclass(frozen=True, slots=True)` storing `id`, `chunk`, one-indexed `rank` (`>= 1`), cosine `distance`, and `similarity_score = 1.0 - distance` (a derived cosine similarity—not a probability or calibrated confidence score). `__post_init__` enforces finite real values (catching `OverflowError` on oversized integers as `ValueError`), rejects booleans, and checks `math.isclose(..., rel_tol=1e-9, abs_tol=1e-9)`.
- **Exceptions** (`exceptions.py`): `RetrievalError` and `InvalidRetrievalRequestError`.

### 3.7 Retrieval Evaluation Framework & Benchmark (`src/ml_compass/evaluation/`, `scripts/`) — *Implemented, Tested & Benchmark-Verified*

- **Pure Metrics (`retrieval_metrics.py`):** Zero-dependency functions `precision_at_k`, `recall_at_k`, `reciprocal_rank_at_k`, `hit_rate_at_k`, and `calculate_retrieval_metrics` (deduplicating repeated retrieved IDs for Precision/Recall while preserving original rank for MRR).
- **Models & Evaluator (`models.py`, `retrieval_evaluator.py`, `exceptions.py`):** `EvaluationQuery` (`query_id`, `query`, `relevant_chunk_ids: frozenset[str]`), `RetrievalMetrics`, `QueryEvaluationResult`, and `RetrievalEvaluationReport`; `RetrievalEvaluator(retriever).evaluate(queries, *, k=5)` calls `DenseRetriever.retrieve(query, top_k=k)` once per query and macro-averages equally.
- **Controlled Benchmark (`data/evaluation/retrieval_benchmark.json`, `scripts/run_retrieval_benchmark.py`):** `28` synthetic ML chunks and `12` queries across `12` ML topics, evaluated at `K=3` and `K=5` in an isolated `tempfile.TemporaryDirectory()` ChromaDB (`storage/chroma/` untouched).

### 3.8 Grounded Generation & RAG Orchestration (`src/ml_compass/generation/`) — *Implemented, Tested & Live-Smoke-Verified*

- **`GeminiAnswerGenerator`** (`gemini_generator.py`): Lazily imports `google.genai` (`google-genai>=3.6.1,<4.0.0`), configures `HttpOptions` + `HttpRetryOptions` (`3` attempts, exponential backoff with jitter on transient HTTP codes `408, 429, 500, 502, 503, 504`, excluding `400, 401, 403`) and `GenerateContentConfig` with `temperature=0.0` and `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)`, reads `GEMINI_API_KEY` and `GEMINI_MODEL` (code default `gemini-3.8-flash`; local `.env` configured to `gemini-3.6-flash`) via `python-dotenv`, builds grounded prompts with `[S1]`, `[S2]` markers treating retrieved text as untrusted reference material, requires at least one valid citation on non-abstentions, and provides `close()` cleanup.
- **`GroundedRAGService`** (`rag_service.py`): Orchestrates `DenseRetriever.retrieve()` (forwarding `document_id` when provided) -> `GeminiAnswerGenerator.generate_answer()`, returning an explicit abstention `GroundedAnswer` (`is_abstention=True`, `citations=()`) without calling Gemini when retrieval returns `()`.
- **`GroundedAnswer` & `SourceCitation`** (`models.py`): Immutable `@dataclass(frozen=True, slots=True)` models validating element types, abstention/citation exclusivity, marker-to-`retrieved_chunks` provenance identity, and duplicate/malformed/out-of-range marker rejection.
- **Exceptions** (`exceptions.py`): `GenerationError` -> `MissingConfigurationError`, `InvalidGenerationRequestError`, `LLMGenerationError`, `InvalidCitationError`.

### 3.9 Application Services & Streamlit UI (`src/ml_compass/app_services.py`, `app.py`) — *Implemented, Tested & Manually Verified*

- **Upload Indexing (`app_services.py`):** `sanitize_pdf_filename()` strips client directory/traversal paths and enforces `.pdf`; `compute_document_id()` hashes sanitized filename + PDF bytes with SHA-256; `index_pdf_bytes()` skips identical duplicates (`has_document()`), writes bytes into `tempfile.TemporaryDirectory()` for `validate_pdf_file()` and `extract_pdf_pages()`, chunks with `chunk_pages(..., document_id=...)`, embeds via `SentenceTransformerEmbedder`, and rolls back only the attempted `document_id` (`delete_by_document_id()`) if `upsert_chunks()` partially fails. `index_uploaded_pdfs()` isolates per-file errors and reports progress.
- **Interactive UI (`app.py`):** Caches `SentenceTransformerEmbedder`, `ChromaVectorStore`, `DenseRetriever`, `GeminiAnswerGenerator`, and `GroundedRAGService` via `@st.cache_resource(show_spinner=False)` without closing them across reruns; renders sidebar multi-PDF upload, persistent Knowledge Base metrics/document list, **Retrieval Scope** selector (`All indexed documents` or disambiguated `{source} · {id[:8]}` / `{source} · legacy`), `st.chat_message` / `st.chat_input` history in `st.session_state`, **Clear Chat**, distinct abstention warnings vs. `[S#]` citation expanders, and sanitized error messages.

---

## 4. Runtime RAG Architecture & Future Roadmap

### Runtime RAG Pipeline

```text
[Implemented: Streamlit PDF Upload & Chat UI (app.py, app_services.py)]
        │
        ├─(Upload)──▶ [PDF Ingestion & Chunking (with SHA-256 document_id)] ──▶ tuple[TextChunk, ...]
        │                     │
        │                     ▼
        │             [SentenceTransformerEmbedder (local_files_only=True first)] ──▶ Normalized float32 (N, 384)
        │                     │
        │                     ▼
        │             [ChromaVectorStore (storage/chroma/, idempotent legacy migration)]
        │
        └─(Question)─▶ [DenseRetriever (optional document_id / source filter)] ──▶ tuple[RetrievedChunk, ...]
                              │
                              ▼
                      [GroundedRAGService + GeminiAnswerGenerator (ThinkingLevel.MINIMAL)] ──▶ GroundedAnswer + SourceCitations
```

### Separate Offline Retrieval Evaluation Harness

```text
[Benchmark Queries (EvaluationQuery)]
        │
        ▼
[Implemented: RetrievalEvaluator (Phase 3.2)] ──(invokes & measures)──▶ [DenseRetriever]
        │
        ▼
[RetrievalEvaluationReport (Precision@K, Recall@K, MRR@K, Hit Rate@K)]
```

### Planned Modules & Future Enhancements (Status: **Not Yet Implemented**)

1. **Knowledge Base Management:** Safe single, multiple, and all-document deletion UI controls.
2. **Multi-Document Retrieval:** Selecting and querying across arbitrary subsets of indexed documents simultaneously.
3. **Retrieval-Precision Tuning:** Hybrid retrieval/reranking and chunking/scoring improvements (in a 50-page manual test, the answer combined Pages 4–5 and cited Page 38 for preprocessing while Page 6 held a more direct explanation).
4. **Summarization, Study & Evaluation Workflows:** Full-document and chapter-wise summarization, ML interview quiz generation and evaluation, and structured study notes.
5. **Conversational Memory & UI Refinement:** Persistent multi-turn conversational memory, professional UI refinement, and API usage/quota protection.
6. **Deployment Boundary:** Cloud deployment is explicitly **out of scope** for the current interview version; ML Compass is designed for local demonstration.
