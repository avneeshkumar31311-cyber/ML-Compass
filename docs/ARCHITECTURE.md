# Architecture Overview

> **Status Summary:**
> - **Implemented & Tested:** Application foundation (`app.py`, `tests/test_smoke.py` [13 tests]), PDF Document Ingestion (`src/ml_compass/ingestion/` [26 tests]), Text Preprocessing & Chunking (`src/ml_compass/chunking/` [95 tests]), Local Embeddings (`src/ml_compass/embeddings/` [12 tests]), Persistent Vector Store (`src/ml_compass/vector_store/` [13 tests]), Dense Retrieval Service (`src/ml_compass/retrieval/` [39 tests]), Retrieval Evaluation Framework & Controlled Benchmark (`src/ml_compass/evaluation/` [90 tests]), Gemini Grounded Q&A & RAG Orchestration (`src/ml_compass/generation/` [28 tests]), and Offline RAG Integration (`tests/integration/` [6 tests]). Full regression suite: `322 passed, 0 failed` (`5` non-fatal PyMuPDF/SWIG `DeprecationWarning`s).
> - **Manually Verified:** Phase 1 PDF-to-chunks integration, real `multi-qa-MiniLM-L6-cos-v1` embedding smoke test, 4-chunk ChromaDB persistence integration test, Phase 3.2 controlled benchmark (`Recall@3=1.0000`, `MRR@3=1.0000`), and Phase 3.3.2 live end-to-end RAG smoke test (`python -m scripts.run_rag_integration_smoke` exited `0`, `ml_compass_rag_smoke.pdf` -> `gemini-3.8-flash` -> `[S1]` citation resolved to page 1, chunk 1; nonexistent source abstained).
> - **Not Supported / Unverified:** OCR for scanned PDFs, complex real-world PDF layouts, and representative real-world PDF benchmark evaluation.
> - **Planned (Not Yet Implemented):** Streamlit upload/chat UI integration (Phase 4 — next), hybrid retrieval & reranking, multi-turn conversation memory, persistent chat history, and quiz/evaluation dashboard workflows.
> - **Detailed Verification Record:** [TEST_LOG.md](TEST_LOG.md) and [phase-1-1-pdf-ingestion-test-report.md](test-reports/phase-1-1-pdf-ingestion-test-report.md)

---

## 1. System Purpose

ML Compass is an AI-powered Machine Learning Knowledge Assistant built around Retrieval-Augmented Generation (RAG) to help learners explore technical ML materials with source-grounded citations and prepare for technical interviews.

---

## 2. Project Structure (Current Repository State)

```text
ML-Compass/
├── app.py                              # Implemented & Tested (Streamlit landing UI)
├── src/
│   ├── __init__.py
│   └── ml_compass/
│       ├── __init__.py                 # Implemented (APP_TITLE, APP_SUBTITLE, APP_VERSION)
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
│   ├── test_smoke.py                   # 13 smoke tests
│   ├── integration/                    # 6 offline E2E RAG integration tests
│   │   ├── __init__.py
│   │   └── test_rag_pipeline.py
│   └── unit/
│       ├── ingestion/                  # 26 ingestion unit tests
│       │   ├── __init__.py
│       │   ├── test_pdf_loader.py
│       │   └── test_pdf_validator.py
│       ├── chunking/                   # 95 chunking unit tests
│       │   ├── __init__.py
│       │   ├── test_models.py
│       │   ├── test_text_chunker.py
│       │   └── test_text_preprocessor.py
│       ├── embeddings/                 # 12 embedding unit tests (fake/injected model)
│       │   ├── __init__.py
│       │   └── test_sentence_transformer.py
│       ├── vector_store/               # 13 vector store tests (tmp_path ChromaDB)
│       │   ├── __init__.py
│       │   └── test_chroma_store.py
│       ├── retrieval/                  # 39 retrieval unit & integration tests
│       │   ├── __init__.py
│       │   ├── test_dense_retriever.py
│       │   └── test_models.py
│       └── evaluation/                 # 90 evaluation & benchmark tests (75 framework + 15 benchmark)
│           ├── __init__.py
│           ├── test_models.py
│           ├── test_retrieval_benchmark.py
│           ├── test_retrieval_evaluator.py
│           └── test_retrieval_metrics.py
│       └── generation/                 # 28 generation unit tests (fake/mocked Gemini client)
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

- **`SentenceTransformerEmbedder`** (`sentence_transformer.py`): Lazily imports `sentence_transformers` (`6.3.0`) and loads `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384` dimensions, `512` max word-piece sequence length, `cpu` default) only on first encoding call; supports `model=` injection for offline unit tests.
- **Methods:** `embed_documents(texts) -> np.ndarray` (via `encode_document()`) and `embed_query(text) -> np.ndarray` (via `encode_query()`), both returning normalized `float32` arrays with `show_progress_bar=False`.
- **Validation & Exceptions (`exceptions.py`):** Uses `get_embedding_dimension()` and `model.tokenizer` to enforce non-empty strings, sequence length limits (`InputTooLongError`), expected shapes, and finite values (`InvalidEmbeddingError`), plus chained load errors (`ModelLoadError`) under `EmbeddingError`.

### 3.5 Persistent Vector Store (`src/ml_compass/vector_store/`) — *Implemented, Tested & Integration-Verified*

- **`ChromaVectorStore`** (`chroma_store.py`): Uses `chromadb.PersistentClient(path=...)` (`1.5.9`) persisting to `storage/chroma/` (git-ignored) and collection `ml_compass_chunks` with `"hnsw:space": "cosine"` and `embedding_function=None` (external embeddings only).
- **Deterministic IDs & Metadata:** Upserts `TextChunk` records with IDs `{source}::p{page_number}::c{chunk_index}`, `document=chunk.text`, and metadata `{"source", "page_number", "chunk_index"}`.
- **Compatibility & Operations:** Stores `embedding_model_name` and `embedding_dimension` in collection metadata and raises `CollectionCompatibilityError` on mismatch; supports `upsert_chunks()`, `search()` (returning `tuple[VectorSearchResult, ...]`), `count()`, `delete_by_source()`, and non-destructive `close()`.

### 3.6 Dense Retrieval Service (`src/ml_compass/retrieval/`) — *Implemented, Tested & Smoke-Verified*

- **`DenseRetriever`** (`dense_retriever.py`): Accepts injected `SentenceTransformerEmbedder` and `ChromaVectorStore` instances and exposes `retrieve(query, *, top_k=5, source=None) -> tuple[RetrievedChunk, ...]`.
- **Query Flow:** Validates `query` (non-empty `str`), `top_k` (`int > 0`, rejecting `bool`), and optional `source` (non-empty `str`) -> embeds the query once via `embedder.embed_query(query)` -> queries `vector_store.search(query_vector, top_k=top_k, where={"source": source} if source is not None else None)` -> preserves ChromaDB ranking and `TextChunk` provenance -> returns an immutable `tuple[RetrievedChunk, ...]` (or `()` when empty). Underlying `EmbeddingError` and `VectorStoreError` exceptions propagate unmodified.
- **`RetrievedChunk` & Score Semantics** (`models.py`): Immutable `@dataclass(frozen=True, slots=True)` storing `id`, `chunk`, one-indexed `rank` (`>= 1`), cosine `distance`, and `similarity_score` (`1.0 - distance`, a derived cosine similarity—not a probability or calibrated confidence score). `__post_init__` enforces finite real values (catching `OverflowError` on oversized integers as `ValueError`), rejects booleans, and checks `math.isclose(..., rel_tol=1e-9, abs_tol=1e-9)`.
- **Exceptions** (`exceptions.py`): `RetrievalError` and `InvalidRetrievalRequestError`.

### 3.7 Retrieval Evaluation Framework & Benchmark (`src/ml_compass/evaluation/`, `scripts/`) — *Implemented, Tested & Benchmark-Verified*

- **Pure Metrics (`retrieval_metrics.py`):** Zero-dependency functions `precision_at_k`, `recall_at_k`, `reciprocal_rank_at_k`, `hit_rate_at_k`, and `calculate_retrieval_metrics` (deduplicating repeated retrieved IDs for Precision/Recall while preserving original rank for MRR).
- **Models & Evaluator (`models.py`, `retrieval_evaluator.py`, `exceptions.py`):** `EvaluationQuery` (`query_id`, `query`, `relevant_chunk_ids: frozenset[str]`), `RetrievalMetrics`, `QueryEvaluationResult`, and `RetrievalEvaluationReport`; `RetrievalEvaluator(retriever).evaluate(queries, *, k=5)` calls `DenseRetriever.retrieve(query, top_k=k)` once per query and macro-averages equally.
- **Controlled Benchmark (`data/evaluation/retrieval_benchmark.json`, `scripts/run_retrieval_benchmark.py`):** `28` synthetic ML chunks and `12` queries across `12` ML topics, evaluated at `K=3` and `K=5` in an isolated `tempfile.TemporaryDirectory()` ChromaDB (`storage/chroma/` untouched).

### 3.8 Grounded Generation & RAG Orchestration (`src/ml_compass/generation/`) — *Implemented, Tested & Live-Smoke-Verified*

- **`GeminiAnswerGenerator`** (`gemini_generator.py`): Lazily imports `google.genai` (`google-genai>=3.6.1,<4.0.0`), configures `HttpOptions` + `HttpRetryOptions` (`3` attempts, exponential backoff with jitter on transient HTTP codes `408, 429, 500, 502, 503, 504`, excluding `400, 401, 403`), reads `GEMINI_API_KEY` and `GEMINI_MODEL` (default `gemini-3.8-flash`) via `python-dotenv`, builds grounded prompts with `[S1]`, `[S2]` markers treating retrieved text as untrusted reference material, requires at least one valid citation on non-abstentions, and provides `close()` cleanup.
- **`GroundedRAGService`** (`rag_service.py`): Orchestrates `DenseRetriever.retrieve()` -> `GeminiAnswerGenerator.generate_answer()`, returning an explicit abstention `GroundedAnswer` (`is_abstention=True`, `citations=()`) without calling Gemini when retrieval returns `()`.
- **`GroundedAnswer` & `SourceCitation`** (`models.py`): Immutable `@dataclass(frozen=True, slots=True)` models validating element types, abstention/citation exclusivity, marker-to-`retrieved_chunks` provenance identity, and duplicate/malformed/out-of-range marker rejection.
- **Exceptions** (`exceptions.py`): `GenerationError` -> `MissingConfigurationError`, `InvalidGenerationRequestError`, `LLMGenerationError`, `InvalidCitationError`.

---

## 4. Future RAG Architecture *(Phase 4 UI & Future Enhancements Planned)*

### Runtime RAG Pipeline

```text
[Planned UI (Phase 4): Streamlit Upload & Chat]
        │
        ▼
[Implemented: PDF Ingestion & Chunking] ──▶ tuple[TextChunk, ...]
        │
        ▼
[Implemented: SentenceTransformerEmbedder] ──▶ Normalized float32 (N, 384)
        │
        ▼
[Implemented: ChromaVectorStore (storage/chroma/)]
        │
        ▼
[Implemented: DenseRetriever (Phase 3.1)] ──▶ tuple[RetrievedChunk, ...]
        │
        ▼
[Implemented: GroundedRAGService + GeminiAnswerGenerator (Phase 3.3)] ──▶ GroundedAnswer + SourceCitations
        │
        ▼
[Planned: Quiz & End-to-End Evaluation Dashboard]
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

### Planned Modules (Status: **Not Yet Implemented**)

1. **Streamlit Upload & Chat UI (Phase 4 — Next):** Wire PDF upload (`data/uploads/`), KB indexing status, and grounded Q&A into `app.py`.
2. **Hybrid Retrieval & Reranking:** Combine dense retrieval with lexical matching/reranking if real-world evaluation shows gaps.
3. **Multi-Turn Memory & Persistent Chat History:** Session/persisted conversational follow-ups.
4. **Study & Evaluation Workflows:** Generate ML interview quizzes and measure end-to-end RAG groundedness quality.
