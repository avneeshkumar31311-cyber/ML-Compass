# Architecture Overview

> **Status Summary:**
> - **Implemented & Tested:** Application foundation (`app.py`, `tests/test_smoke.py` [13 tests]), PDF Document Ingestion (`src/ml_compass/ingestion/`, `tests/unit/ingestion/` [26 tests: 13 loader + 13 validator]), and Text Preprocessing & Chunking (`src/ml_compass/chunking/`, `tests/unit/chunking/` [95 tests: 22 models + 24 preprocessor + 49 chunker]). Full regression suite: `134 passed, 5 warnings, 0 failures` (`.venv/bin/python -m pytest -v`).
> - **Manually Verified:** `extract_pdf_pages()` on a generated two-page PDF (`ml_compass_smoke_sample.pdf`) and end-to-end `extract_pdf_pages() -> chunk_pages()` integration on a two-page ML PDF (`ml_compass_phase1_integration.pdf`, `2` pages -> `4` chunks).
> - **Not Supported / Unverified:** OCR for scanned PDFs and complex real-world PDF layouts.
> - **Planned (Not Yet Implemented):** Embeddings (`Sentence Transformers`), ChromaDB vector store (`storage/`), hybrid retrieval, Gemini Q&A, Streamlit upload/chat UI wiring, quiz generation, and RAG evaluation.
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
│       └── chunking/                   # Implemented, Tested & Manually Verified
│           ├── __init__.py
│           ├── models.py
│           ├── text_chunker.py
│           └── text_preprocessor.py
├── tests/
│   ├── test_smoke.py                   # 13 smoke tests
│   └── unit/
│       ├── ingestion/                  # 26 ingestion unit tests
│       │   ├── __init__.py
│       │   ├── test_pdf_loader.py
│       │   └── test_pdf_validator.py
│       └── chunking/                   # 95 chunking unit tests
│           ├── __init__.py
│           ├── test_models.py
│           ├── test_text_chunker.py
│           └── test_text_preprocessor.py
├── docs/                               # Architecture, ADRs, memo, logs, interview bank
├── data/uploads/                       # Reserved for future PDF uploads (git-ignored)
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

---

## 4. Future RAG Architecture *(Planned — Not Yet Implemented)*

```text
[Planned UI: Streamlit Upload & Chat]
        │
        ▼
[Implemented: PDF Ingestion] ──▶ PDFIngestionResult
        │
        ▼
[Implemented: Normalization & Chunking] ──▶ tuple[TextChunk, ...] + (source, page_number, chunk_index)
        │
        ▼
[Planned: Sentence Transformers] ──▶ Dense Embeddings
        │
        ▼
[Planned: ChromaDB (storage/)] ◀──▶ [Planned: Hybrid Retrieval]
                                            │
                                            ▼
                                 [Planned: Gemini API RAG + Citations]
                                            │
                                            ▼
                                 [Planned: Quiz & Evaluation Dashboard]
```

### Planned Modules (Status: **Not Yet Implemented**)

1. **Embeddings & Vector Store:** Embed `TextChunk` records using Sentence Transformers and store vectors + `(source, page_number, chunk_index)` metadata in ChromaDB under `storage/`.
2. **Hybrid Retrieval:** Combine semantic vector search with lexical matching for exact ML terminology.
3. **Generation & Grounded Citations:** Query Gemini API (`GEMINI_API_KEY`, `GEMINI_MODEL`) using retrieved context and cite `(source, page_number)`.
4. **Streamlit Upload & Chat UI:** Wire PDF upload (`data/uploads/`), KB indexing status, and grounded Q&A into `app.py`.
5. **Study & Evaluation Workflows:** Generate ML interview quizzes and measure RAG retrieval/groundedness quality.
