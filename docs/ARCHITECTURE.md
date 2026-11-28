# Architecture Overview

> **Status Summary:**
> - **Implemented & Tested:** Application foundation (`app.py`, `tests/test_smoke.py` [13 tests]), PDF Document Ingestion (`src/ml_compass/ingestion/`, `tests/unit/ingestion/` [26 tests: 13 loader + 13 validator]). Full regression suite: `39 passed, 5 warnings, 0 failures` (`python -m pytest -v` / `python -m pytest -ra`).
> - **Manually Verified:** `extract_pdf_pages()` on a generated two-page text PDF (`ml_compass_smoke_sample.pdf`).
> - **Not Supported / Unverified:** OCR for scanned PDFs and complex real-world PDF layouts.
> - **Planned (Not Yet Implemented):** Preprocessing & chunking, embeddings, ChromaDB vector store, hybrid retrieval, Gemini Q&A, Streamlit upload/chat UI wiring, quiz generation, and RAG evaluation.
> - **Detailed Verification Record:** [phase-1-1-pdf-ingestion-test-report.md](test-reports/phase-1-1-pdf-ingestion-test-report.md)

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
│       └── ingestion/                  # Implemented, Tested & Manually Verified
│           ├── __init__.py
│           ├── exceptions.py
│           ├── models.py
│           ├── pdf_loader.py
│           └── pdf_validator.py
├── tests/
│   ├── test_smoke.py                   # 13 smoke tests
│   └── unit/
│       └── ingestion/                  # 26 ingestion unit tests
│           ├── __init__.py
│           ├── test_pdf_loader.py
│           └── test_pdf_validator.py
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

---

## 4. Future RAG Architecture *(Planned — Not Yet Implemented)*

```text
[Planned UI: Streamlit Upload & Chat]
        │
        ▼
[Implemented: PDF Ingestion] ──▶ PDFIngestionResult
        │
        ▼
[Planned: Preprocessing & Chunking] ──▶ Text Chunks + (source, page_number)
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

1. **Preprocessing & Chunking:** Split `ExtractedPage` text into sized chunks with overlap while preserving `source` and `page_number`.
2. **Embeddings & Vector Store:** Embed chunks using Sentence Transformers and store vectors + metadata in ChromaDB under `storage/`.
3. **Hybrid Retrieval:** Combine semantic vector search with lexical matching for exact ML terminology.
4. **Generation & Grounded Citations:** Query Gemini API (`GEMINI_API_KEY`, `GEMINI_MODEL`) using retrieved context and cite `(source, page_number)`.
5. **Study & Evaluation Workflows:** Generate ML interview quizzes and measure RAG retrieval/groundedness quality.
