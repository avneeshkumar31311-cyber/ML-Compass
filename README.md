# ML Compass

AI-powered Machine Learning Knowledge Assistant built using Retrieval-Augmented Generation (RAG).

## Project Objective

Build a modular, source-grounded Machine Learning knowledge assistant that enables learners and practitioners to index technical documents, retrieve relevant context accurately, and prepare effectively for ML interviews.

## Problem Statement

Technical learning materials are scattered across documents and resources. ML Compass aims to provide a source-grounded assistant for exploring technical documents and preparing for ML interviews.

## Implementation Status

### Implemented Features (Current State)

- Repository and Python package structure (`app.py`, `src/ml_compass/`, `tests/`, `docs/`, `data/uploads/`, `storage/`)
- Initial Streamlit application shell with:
  - Application title and subtitle
  - Welcome section and project overview
  - Knowledge-base status display indicating no documents are indexed yet
  - Overview of planned capabilities
- Environment variable template (`.env.example`) with `.env` excluded via `.gitignore`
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

### Planned Features (Not Yet Implemented)

- Streamlit PDF upload UI integration
- Semantic embeddings
- Vector database integration
- Hybrid retrieval
- RAG-based question answering
- Source citations
- Interview quiz generation
- RAG evaluation dashboard

## Technology Stack

### Currently Installed Foundation Dependencies

- **Python** `3.12.7` (configured via `pyenv` and `.venv`)
- **Streamlit** (web UI foundation)
- **PyMuPDF** (installed for future PDF parsing)
- **python-dotenv** (installed for environment configuration)
- **pytest** (installed for upcoming test suites)

### Planned Stack Additions

- **Sentence Transformers** (semantic embeddings)
- **ChromaDB** (vector database)
- **Gemini API** (LLM generation)

## Project Structure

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
│   └── LEARNING_NOTES.md
├── data/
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

## Launching the Application

With `.venv` activated, run:

```bash
streamlit run app.py
```
