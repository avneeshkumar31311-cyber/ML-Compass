# ML Compass — Technical Interview Question Bank

Comprehensive interview preparation guide grounded in the actual **ML Compass** codebase, architecture, and test suite.

> **Scope Legend:**
> - Sections **1–13** cover **Implemented & Tested** parts of ML Compass.
> - Sections **14–16** include **FUTURE TOPICS** (marked explicitly) for upcoming RAG milestones and architectural trade-off discussions.

---

## 1. Project Overview

### Basic
- **Q: What problem does ML Compass solve, and what has been built so far?**
  - **Answer:** Technical ML study materials are scattered across PDFs and notes. ML Compass aims to provide a source-grounded RAG assistant for exploring those materials and preparing for interviews. So far, the foundation Streamlit UI (`app.py`), isolated Python 3.12.7 environment, smoke tests (`tests/test_smoke.py`), and standalone PDF ingestion package (`src/ml_compass/ingestion/`) are implemented and tested (39 tests passing). Chunking, embeddings, ChromaDB, and Gemini Q&A are planned next.

### Intermediate
- **Q: Why did you build PDF ingestion before adding the Streamlit file uploader or LLM chat?**
  - **Answer:** Ingestion is the data contract for the entire RAG pipeline. Getting clean text, one-indexed page metadata, filename-only provenance, and reliable error handling right—and verifying it with 26 unit tests—prevents garbage-in/garbage-out failures later in chunking and retrieval.

### Advanced Follow-up
- **Q: How do you communicate project status accurately to stakeholders or interviewers when a system is partially built?**
  - **Answer:** Maintain strict boundaries between *Implemented*, *Tested*, *Manually Verified*, and *Planned* in `README.md`, `ARCHITECTURE.md`, and `TEST_LOG.md`, and avoid exposing unimplemented UI controls (like disabled chat boxes or stubbed API calls) in `app.py`.

---

## 2. Architecture and Modular Design

### Basic
- **Q: Why is application logic placed in `src/ml_compass/` instead of directly inside `app.py`?**
  - **Answer:** Keeping domain logic in `src/ml_compass/` decouples PDF processing from Streamlit's UI execution loop. `src/ml_compass/ingestion/` has zero imports from `streamlit` or LLM SDKs, so it can be unit-tested fast in isolation and reused from CLI scripts, batch indexers, or FastAPI later.

### Intermediate
- **Q: Why separate `pdf_validator.py` from `pdf_loader.py`?**
  - **Answer:** Single responsibility. `validate_pdf_file()` checks OS/filesystem preconditions (type, non-empty string, `~` expansion, existence, regular file, `.pdf` extension, non-zero bytes), while `extract_pdf_pages()` handles PyMuPDF parsing, encryption, page iteration, and text cleanup.

### Advanced Follow-up
- **Q: How would you swap PyMuPDF for another parser (e.g., `pdfplumber` or `PyMuPDF4LLM`) without breaking downstream chunking?**
  - **Answer:** Downstream modules only depend on the public interface in `src/ml_compass/ingestion/__init__.py` (`extract_pdf_pages(file_path) -> PDFIngestionResult` returning `ExtractedPage` instances and raising `PDFIngestionError` subclasses). Replacing the internal implementation inside `pdf_loader.py` leaves callers untouched.

### Practical Debugging
- **Q: If `app.py` raises `ModuleNotFoundError: No module named 'src'` when launched from another directory, why does that happen and how do you diagnose it?**
  - **Answer:** Python resolves `from src.ml_compass import ...` relative to `sys.path[0]` (the script directory or working directory). Running `streamlit run app.py` from the project root puts `ML-Compass/` on `sys.path`; packaging with `pyproject.toml` (`pip install -e .`) is the clean long-term fix if the project needs to be run from arbitrary working directories.

---

## 3. Python Fundamentals

### Basic
- **Q: Why use a virtual environment (`.venv`) alongside `pyenv`?**
  - **Answer:** `pyenv` pins the exact Python interpreter version (`3.12.7` via `.python-version`), while `.venv` isolates project dependencies (`streamlit==1.67.0`, `pymupdf==2.2`, `python-dotenv==1.2.4`, `pytest==9.2.0`) from macOS system Python and other projects.

### Intermediate
- **Q: Why does `pdf_validator.py` use `pathlib.Path` instead of `os.path` string manipulation?**
  - **Answer:** `Path` provides object-oriented, cross-platform methods (`expanduser()`, `exists()`, `is_file()`, `suffix`, `stat().st_size`, `.name`) in a clean, readable API, while `validate_pdf_file` still accepts `str | Path` for caller convenience.
- **Q: Why did `validate_pdf_file` use `Path(file_path).expanduser()` without `.resolve()`?**
  - **Answer:** On macOS, `/var` is a symlink to `/private/var`. Calling `.resolve()` rewrites temporary paths (like pytest's `tmp_path`), whereas `.expanduser()` expands `~` cleanly without unexpectedly mutating path prefixes.

### Advanced Follow-up
- **Q: What does `from __future__ import ...` or `str | Path` tell you about the minimum Python version?**
  - **Answer:** Union syntax `str | Path` (PEP 604) requires Python 3.10+, which fits cleanly with our `3.12.7` runtime.

---

## 4. Git and Development Workflow

### Basic
- **Q: What should never be committed to Git in a Python + AI project like ML Compass?**
  - **Answer:** Real API keys (`.env`), virtual environments (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`), user-uploaded documents (`data/uploads/`), and generated local vector databases (`storage/chroma/`). All of these are excluded in `.gitignore`, while `.env.example` is tracked with empty keys (`GEMINI_API_KEY=`, `GEMINI_MODEL=`).

### Intermediate
- **Q: How does `.gitignore` keep `.env` ignored while still tracking `.env.example`?**
  - **Answer:** `.gitignore` ignores `.env` and `.env.*` and then explicitly un-ignores `.env.example` using the negation pattern `!.env.example`.

### Practical Debugging
- **Q: During Milestone 0.1, cached GitHub credentials blocked a push. How do you debug and fix that on macOS?**
  - **Answer:** Inspect `git remote -v` and macOS Keychain (`git credential-osxkeychain erase` or updating the GitHub token/SSH remote) so Git authenticates as the owning account (`avneeshkumar31311-cyber`).

---

## 5. PDF Processing

### Basic
- **Q: What is the difference between PDF parsing and text extraction?**
  - **Answer:** PDF parsing decodes the binary PDF file structure (header, cross-reference table, object streams, encryption dictionary, and page tree) to verify the file is a valid PDF (`pymupdf.open(..., filetype="pdf")`, `document.needs_pass`, `document.is_pdf`). Text extraction walks each page's content stream (`page.get_text("text", sort=True)`) to recover human-readable strings in reading order.
- **Q: Why isn't checking `.pdf` at the end of a filename enough to know a file is a valid PDF?**
  - **Answer:** Any text file, image, or corrupted download can be renamed to `.pdf`. In ML Compass, `validate_pdf_file` checks filesystem invariants and `.pdf` suffix, and `extract_pdf_pages` verifies actual PDF structure via PyMuPDF (`filetype="pdf"` and `document.is_pdf`).

### Intermediate
- **Q: Why does ML Compass extract text at the page level (`ExtractedPage`) rather than concatenating the whole PDF into one string?**
  - **Answer:** Page-level extraction preserves exact 1-indexed `page_number` provenance, allows blank pages to be skipped and tracked in `skipped_page_numbers` without corrupting subsequent page numbers, and gives downstream chunking clean page boundaries for citations.
- **Q: How does `pdf_loader.py` clean extracted text without ruining document formatting?**
  - **Answer:** `_clean_page_text()` normalizes `\r\n` and `\r` to `\n`, strips trailing spaces on each line (`line.rstrip()`), and calls `.strip()` on the whole page text—removing outer noise while keeping meaningful internal line breaks intact.

### Advanced Follow-up
- **Q: What happens when a PDF has 4 pages where pages 2 and 4 are blank?**
  - **Answer:** Pages 1 and 3 produce `ExtractedPage` objects with `page_number=1` and `page_number=3` (not renumbered to 1 and 2), while `skipped_page_numbers` records `(2, 4)` and `total_pages` remains `4`.

---

## 6. PyMuPDF

### Basic
- **Q: Why pass `filetype="pdf"` to `pymupdf.open(validated_path, filetype="pdf")`?**
  - **Answer:** PyMuPDF supports multiple document and image formats (XPS, EPUB, SVG, PNG, etc.). Passing `filetype="pdf"` forces PyMuPDF to parse the file strictly as a PDF and raise `pymupdf.FileDataError` if a non-PDF file was renamed to `.pdf`.

### Intermediate
- **Q: Why does `pdf_loader.py` call `page.get_text("text", sort=True)` instead of plain `page.get_text()`?**
  - **Answer:** `sort=True` sorts extracted text blocks/lines by reading coordinates rather than internal PDF stream order, which improves reading order on multi-column or out-of-order PDF streams.
- **Q: How does `pdf_loader.py` ensure PyMuPDF file handles are never leaked?**
  - **Answer:** Once `pymupdf.open(...)` returns a `document`, all inspection and page iteration runs inside a `try ... finally: document.close()` block, guaranteeing closure on success, `EncryptedPDFError`, `InvalidPDFError`, or even unexpected errors.

### Practical Debugging
- **Q: Why did PyMuPDF `2.2` emit `DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute` on Python 3.12?**
  - **Answer:** It comes from PyMuPDF's compiled SWIG wrapper types during module import in Python 3.12 (`<frozen importlib._bootstrap>:488`). It is non-fatal and upstream to `pymupdf`.

---

## 7. Document Metadata

### Basic
- **Q: Why store only `validated_path.name` in `source` instead of `str(validated_path)`?**
  - **Answer:** Storing the original filename (`"transformers.pdf"`) avoids leaking machine-specific absolute paths (e.g. `/Users/.../data/uploads/...`) into vector databases, logs, or UI citations, and keeps citations portable across environments.

### Intermediate
- **Q: Why convert PyMuPDF's `page_index` to one-indexed `page_number = page_index + 1` at ingestion time?**
  - **Answer:** PyMuPDF indexes pages starting at `0`, while human readers and PDF viewers number pages starting at `1`. Converting at ingestion time prevents off-by-one citation mismatches throughout chunking, retrieval, and UI display.

---

## 8. Dataclasses and Type Hints

### Basic
- **Q: Why use `@dataclass(frozen=True, slots=True)` for `ExtractedPage` and `PDFIngestionResult`?**
  - **Answer:** `frozen=True` makes extracted ingestion records immutable so downstream stages cannot accidentally mutate page text or page numbers; `slots=True` reduces per-instance memory overhead and catches typo attribute assignments.

### Intermediate
- **Q: Why do `PDFIngestionResult.pages` and `skipped_page_numbers` use `tuple` instead of `list`?**
  - **Answer:** Because `PDFIngestionResult` is a frozen dataclass—using immutable `tuple` fields ensures the container itself cannot be mutated (`result.pages.append(...)` is impossible), preserving true immutability.
- **Q: What invariant does `ExtractedPage.__post_init__` enforce?**
  - **Answer:** It raises `ValueError` if `page_number < 1` (preventing zero-indexed bugs) or if `source` is empty.

---

## 9. Exception Handling

### Basic
- **Q: Why define a custom exception hierarchy (`PDFIngestionError` -> `InvalidPDFError`, `EncryptedPDFError`, `NoExtractableTextError`)?**
  - **Answer:** Callers (like a future Streamlit UI) can catch `PDFIngestionError` uniformly to show clean, actionable messages, while tests and specialized handlers can catch specific failure modes (`EncryptedPDFError` vs. `NoExtractableTextError`).

### Intermediate
- **Q: Why shouldn't `extract_pdf_pages` wrap everything in `except Exception as exc: raise InvalidPDFError(...)`?**
  - **Answer:** Broad `except Exception` hides real programming bugs (such as `TypeError` or `AttributeError`) behind misleading user errors. `pdf_loader.py` catches only specific PyMuPDF data exceptions (`pymupdf.EmptyFileError`, `pymupdf.FileDataError`) so unexpected bugs still surface immediately.

### Practical Debugging
- **Q: A PDF opens with `needs_pass == False` but raises `NoExtractableTextError`. How do you diagnose why?**
  - **Answer:** Either every page is blank/whitespace, or the pages contain raster images without an embedded text layer (scanned PDF). Inspecting `page.get_text()` vs `page.get_images()` confirms whether the document requires OCR.

---

## 10. Unit and Integration Testing

### Basic
- **Q: What is the difference between `tests/test_smoke.py` and `tests/unit/ingestion/`?**
  - **Answer:** `tests/test_smoke.py` runs high-level checks using Streamlit `AppTest` to verify `app.py` renders without exceptions and required config/packages exist (`13` tests). `tests/unit/ingestion/` tests the ingestion unit contracts—validation rules (`13` tests in `test_pdf_validator.py`) and extraction outputs, metadata, and error paths (`13` tests in `test_pdf_loader.py`). Together they form the `39`-test regression suite (`python -m pytest -v` / `python -m pytest -ra`).
- **Q: Why perform both automated unit tests and manual smoke verification?**
  - **Answer:** Automated unit tests (`26` ingestion tests) verify repeatable edge cases, exceptions, and invariants in under a second on every change (`0.58s` full suite). Manual verification exercises the real public API (`from src.ml_compass.ingestion import extract_pdf_pages`) on a generated two-page PDF (`ml_compass_smoke_sample.pdf`) so a human inspects actual printed `PDFIngestionResult` output and confirms end-to-end usability before moving to the next phase.

### Intermediate
- **Q: Why use Streamlit's `AppTest` instead of launching a live browser for smoke tests?**
  - **Answer:** `AppTest.from_file("app.py").run()` executes the Streamlit script headlessly in milliseconds without needing a running server, browser driver, or network port.

---

## 11. Test Fixtures and Temporary Files

### Basic
- **Q: Why generate test PDFs programmatically inside `tmp_path` instead of committing sample PDFs to `tests/`?**
  - **Answer:** Programmatic PyMuPDF fixtures keep the repository lightweight, avoid binary diffs in Git, make test expectations explicit right inside each test function, and clean up automatically via pytest's `tmp_path`.

### Intermediate
- **Q: Why did `test_validate_pdf_file_expands_user_home_notation` use `monkeypatch.setenv("HOME", str(tmp_path))`?**
  - **Answer:** It tests `~` expansion deterministically without reading or writing anything in the developer's real home directory.

---

## 12. Edge-Case Testing

### Intermediate
- **Q: Why was `monkeypatch` used for the zero-page PDF test when most other tests used real PDFs on disk?**
  - **Answer:** PyMuPDF refuses to save a zero-page PDF to disk (`cannot save with zero pages`). A minimal fake `ZeroPageDocument` lets us test the `if total_pages == 0:` guard and `document.close()` cleanup without modifying production code.

### Practical Debugging
- **Q: How did we verify that `document.close()` runs even when an exception occurs mid-extraction?**
  - **Answer:** By wrapping `pymupdf.open` in a test spy (`TrackedDocument` and `BrokenPageDocument`) and asserting `close()` was invoked both on normal completion, on `EncryptedPDFError`, and when `load_page` raised an unexpected `TypeError`.

---

## 13. OCR and Scanned Documents

### Basic
- **Q: Why does a scanned PDF raise `NoExtractableTextError` in ML Compass?**
  - **Answer:** Scanned PDFs store images of pages rather than embedded character/font streams. Since PyMuPDF text extraction reads text streams, `get_text()` returns empty strings. Because OCR is not implemented in Phase 1.1, `extract_pdf_pages` raises `NoExtractableTextError` with a clear notice that OCR is not currently supported.

### Advanced Follow-up
- **Q: How would you integrate OCR cleanly in a future phase without breaking the current ingestion contract?**
  - **Answer:** Keep `extract_pdf_pages()` returning `PDFIngestionResult` with `ExtractedPage` objects. When `cleaned_text` is empty on a page (or all pages), an optional OCR fallback (e.g., Tesseract or vision-based OCR behind a feature flag) could populate `ExtractedPage.text` while still preserving `source` and 1-indexed `page_number`.

---

## 14. Future NLP and Embedding Topics `[FUTURE TOPICS — NOT YET IMPLEMENTED]`

> *The following components are planned and not yet implemented in ML Compass.*

- **Q `[FUTURE]`: Why must ingestion happen before chunking, and how should chunks preserve `ExtractedPage` metadata?**
  - **Answer:** Chunkers split long text to fit embedding model context windows and improve retrieval precision. Each chunk created from an `ExtractedPage` should inherit `source` and `page_number` (plus a `chunk_index`) so retrieved snippets can cite exact page numbers.
- **Q `[FUTURE]`: What trade-offs exist when choosing chunk size and chunk overlap for technical ML PDFs?**
  - **Answer:** Smaller chunks improve precision on focused definitions but can split equations or multi-step derivations; larger chunks preserve context but dilute vector similarity. Overlap (e.g., 10–20%) helps prevent boundary loss across paragraphs.
- **Q `[FUTURE]`: How do dense embeddings (`Sentence Transformers`) differ from sparse keyword matching (BM25)?**
  - **Answer:** Dense embeddings capture semantic similarity (synonyms, paraphrasing), while sparse lexical methods match exact technical acronyms and symbols (`AdamW`, `L2`, `BLEU`, `LoRA`).

---

## 15. Future RAG Architecture `[FUTURE TOPICS — NOT YET IMPLEMENTED]`

> *The following components are planned and not yet implemented in ML Compass.*

- **Q `[FUTURE / INTEGRATION]`: How does the implemented ingestion module connect to the future RAG pipeline?**
  - **Answer:** Downstream preprocessing/chunking will call `extract_pdf_pages(file_path)` from `src.ml_compass.ingestion` to receive an immutable `PDFIngestionResult`. Each `ExtractedPage(text, source, page_number)` provides clean text plus filename-only `source` and 1-indexed `page_number` metadata. Chunkers will split `page.text` into retrieval chunks while copying `(source, page_number)` into chunk metadata, Sentence Transformers will embed those chunks, ChromaDB (`storage/`) will persist vectors + metadata, and Gemini API responses will cite `(source, page_number)` directly from retrieved chunks.
- **Q `[FUTURE]`: Why does ML Compass plan to use hybrid retrieval instead of vector search alone?**
  - **Answer:** ML literature relies heavily on exact model names, equations, hyperparameters, and acronyms where pure dense vectors can miss exact lexical matches; combining dense + lexical retrieval improves recall and precision.
- **Q `[FUTURE]`: How will source citations prevent hallucinations when integrating the Gemini API?**
  - **Answer:** Grounding prompts instruct the LLM to answer strictly from retrieved chunks and cite `source` + `page_number`, while evaluation checks faithfulness against retrieved context.
- **Q `[FUTURE]`: How would you evaluate a RAG pipeline before trusting it for interview prep?**
  - **Answer:** Track retrieval metrics (Hit Rate@k, MRR, Recall@k) on curated Q&A pairs and generation metrics (groundedness/faithfulness, answer relevance, citation accuracy).

---

## 16. PDF Ingestion — Structured Tiered Q&A Reference

> This section organises the most commonly asked interview questions about the Phase 1.1 implementation into explicit **BASIC / INTERMEDIATE / ADVANCED** tiers for quick drill-down review.

---

### BASIC

**Q: What is PDF parsing?**
- **Answer:** PDF parsing is the process of decoding the binary PDF file format — its header, cross-reference table, object tree, and content streams — to determine whether a file is a valid PDF, how many pages it contains, and whether it is password-protected. In ML Compass, `pymupdf.open(validated_path, filetype="pdf")` performs parsing; it checks `document.needs_pass` and `document.is_pdf` before any text is read.
- **Technical reasoning:** A file ending in `.pdf` can be a renamed image or corrupt download. Parsing validates the structure, not just the extension.
- **Example from our implementation:** `extract_pdf_pages()` in `pdf_loader.py` calls `pymupdf.open` and raises `InvalidPDFError` if `pymupdf.FileDataError` is thrown during parsing.
- **Follow-up:** *"How is parsing different from text extraction?"* — Parsing validates structure; extraction walks each page's content stream with `page.get_text("text", sort=True)` to recover characters.

**Q: What is PyMuPDF?**
- **Answer:** PyMuPDF (`pymupdf`) is a Python binding for the MuPDF C library. It provides fast, local PDF parsing and text extraction, checks encryption state (`needs_pass`), verifies PDF integrity (`is_pdf`), counts pages (`page_count`), and reads text in reading order (`get_text("text", sort=True)`). ML Compass uses `pymupdf==2.2`.
- **Technical reasoning:** Chosen for its speed, zero-network operation, low additional dependency footprint, and direct page-level API control.
- **Example from our implementation:** `import pymupdf` in `pdf_loader.py`; `page.get_text("text", sort=True)` extracts one page at a time.
- **Follow-up:** *"What alternatives exist?"* — PyMuPDF4LLM (Markdown output), pdfplumber (table focus), Unstructured (multi-format). See ADR-003.

**Q: What is metadata in the context of PDF ingestion?**
- **Answer:** Metadata is structured data *about* each extracted page — specifically `source` (the original PDF filename) and `page_number` (the one-indexed page position). This provenance allows future RAG citations to tell users exactly which document and page answered their query.
- **Technical reasoning:** Without metadata, text chunks are anonymous and cannot be cited accurately in a RAG response.
- **Example from our implementation:** `ExtractedPage(text=..., source="transformers.pdf", page_number=3)` stores `source = validated_path.name` (never the full path) and `page_number = page_index + 1`.
- **Follow-up:** *"Why only the filename and not the full path?"* — Absolute paths like `/Users/avneesh/.../data/uploads/file.pdf` leak machine-specific information and break portability.

**Q: Why extract PDFs page by page rather than loading the whole document as one string?**
- **Answer:** Page-by-page extraction preserves one-indexed `page_number` provenance for each chunk of text, allows empty pages to be tracked in `skipped_page_numbers` without corrupting subsequent numbering, and gives downstream chunking clear natural boundaries for retrieval citations.
- **Technical reasoning:** If the whole document were concatenated, you would lose exact page attribution — the RAG system could not tell users "this answer is from page 7".
- **Example from our implementation:** `for page_index in range(total_pages): page_number = page_index + 1` in `pdf_loader.py`.
- **Follow-up:** *"What happens to blank pages?"* — They are appended to `skipped_page_numbers` and are not included in `pages`; `total_pages` still reflects the real document count.

**Q: What is a dataclass?**
- **Answer:** A Python dataclass (`@dataclass`) is a decorator that auto-generates `__init__`, `__repr__`, and `__eq__` methods for a class whose purpose is to hold typed data, reducing boilerplate significantly.
- **Technical reasoning:** Explicit field names and types make code self-documenting and enable IDE type-checking. `frozen=True` adds immutability; `slots=True` reduces memory overhead.
- **Example from our implementation:** `@dataclass(frozen=True, slots=True) class ExtractedPage` with fields `text: str`, `source: str`, `page_number: int` and a `__post_init__` guard enforcing `page_number >= 1`.
- **Follow-up:** *"Why frozen=True?"* — So `extracted_page.page_number = 0` raises `FrozenInstanceError` downstream, preventing accidental metadata corruption.

---

### INTERMEDIATE

**Q: How does our ingestion pipeline work end to end?**
- **Answer:**
  1. `extract_pdf_pages(file_path)` is called with a `str | Path`.
  2. `validate_pdf_file(file_path)` checks type, non-empty string, `~` expansion, path existence, regular file, `.pdf` suffix (case-insensitive), and non-zero byte size — raising `InvalidPDFError` on any failure.
  3. `pymupdf.open(validated_path, filetype="pdf")` opens the document; `EmptyFileError`/`FileDataError` → `InvalidPDFError`.
  4. Inside `try...finally: document.close()`, the loader checks `needs_pass` → `EncryptedPDFError`, `is_pdf` → `InvalidPDFError`, `page_count == 0` → `InvalidPDFError`.
  5. For each page: `page.get_text("text", sort=True)` → `_clean_page_text()` strips trailing whitespace and normalises line endings. Empty result → `skipped_page_numbers`. Non-empty → `ExtractedPage(text, source, page_number)`.
  6. If no pages extracted → `NoExtractableTextError` (OCR not supported).
  7. Returns `PDFIngestionResult(source, total_pages, tuple(pages), tuple(skipped_page_numbers))`.
- **Example:** `from src.ml_compass.ingestion import extract_pdf_pages; result = extract_pdf_pages("paper.pdf")`
- **Follow-up:** *"Where would you add OCR support?"* — After `get_text()` returns empty, before appending to `skipped_page_numbers`, call an optional OCR backend.

**Q: How are page numbers preserved and kept accurate throughout extraction?**
- **Answer:** PyMuPDF uses zero-based `page_index` internally. `pdf_loader.py` converts immediately: `page_number = page_index + 1`. This one-indexed value is stored immutably in `ExtractedPage.page_number` and enforced by `__post_init__` (`page_number >= 1`). It is never renumbered based on skipped pages — a document with 4 pages where pages 2 and 4 are blank yields `page_number` values of `1` and `3`, not `1` and `2`.
- **Follow-up:** *"Why not renumber after skipping?"* — Renumbering would break citations; users would look up page 2 in their PDF reader but find the content is actually on page 3.

**Q: Why use custom exceptions rather than built-in Python exceptions?**
- **Answer:** `PDFIngestionError` → `InvalidPDFError` / `EncryptedPDFError` / `NoExtractableTextError` lets callers write `except PDFIngestionError as e: show_user_message(str(e))` or handle specific sub-cases. Using plain `ValueError` or `IOError` forces callers to parse string messages to distinguish failure modes, which is fragile. Custom exceptions also carry meaning: `EncryptedPDFError` unambiguously means "password needed".
- **Follow-up:** *"Why not catch bare Exception and convert everything?"* — It would hide real bugs (`TypeError`, `AttributeError`) behind misleading PDF error messages.

**Q: How do we handle encrypted PDFs?**
- **Answer:** After `pymupdf.open()` succeeds (the file is a valid PDF and not corrupted), `document.needs_pass` is checked. If `True`, the document is password-protected and cannot be read without the password, so `EncryptedPDFError` is raised immediately — before any page iteration — with a clear message: `"The PDF '{source_name}' is password-protected and cannot be processed."` Resource cleanup still occurs via `finally: document.close()`.
- **Follow-up:** *"Could we support password-protected PDFs?"* — Yes, `pymupdf.Document.authenticate(password)` could be called after open with an optional `password` argument; this is a planned future enhancement.

**Q: Why separate validation (`pdf_validator.py`) from extraction (`pdf_loader.py`)?**
- **Answer:** Single responsibility principle. `validate_pdf_file()` performs all OS/filesystem checks (path type, emptiness, `~` expansion, existence, is_file, suffix, byte size) and returns a trusted `Path`. `extract_pdf_pages()` can then assume the path is valid and focus exclusively on PyMuPDF operations (parse, decrypt check, page count, iteration, cleanup). This also makes each function independently testable: 13 validator tests and 13 loader tests with no overlap.
- **Follow-up:** *"What happens if you skip validation?"* — PyMuPDF would receive raw user input and produce cryptic `FileNotFoundError` or `EmptyFileError` messages that the caller cannot map to user-friendly errors.

**Q: How does Pytest test the ingestion module?**
- **Answer:** The test suite in `tests/unit/ingestion/` uses:
  - `tmp_path` fixture — provides a fresh temporary folder per test; PyMuPDF creates sample PDFs (1-page, multi-page, encrypted, blank, corrupted) programmatically inside it; cleanup is automatic.
  - `monkeypatch` — overrides `HOME` for `~` expansion tests; replaces `pymupdf.open` with fake documents (zero-page guard, error tracking).
  - Direct `pytest.raises(InvalidPDFError)` / `pytest.raises(EncryptedPDFError)` etc. for each error path.
  - `test_pdf_validator.py` (13 tests): non-string input, empty string, missing file, directory, wrong extension, zero bytes, valid file.
  - `test_pdf_loader.py` (13 tests): single-page, multi-page, source/page metadata, blank-page skipping, encrypted, corrupted, zero-page (via monkeypatch), `document.close()` on success/error.
- **Follow-up:** *"Why create PDFs with PyMuPDF in tests instead of committing sample PDFs?"* — Keeps repository lightweight, makes test expectations explicit in code, avoids binary Git diffs.

---

### ADVANCED

**Q: How would you process scanned PDFs (OCR)?**
- **Answer:** Scanned PDFs contain raster images per page with no embedded text stream. `page.get_text()` returns an empty string, which currently triggers `NoExtractableTextError`. To add OCR: detect empty pages, run a vision OCR library (e.g., `pytesseract` over `page.get_pixmap()`, or a vision-API-based approach) to extract text, then populate `ExtractedPage.text` normally. The public API (`extract_pdf_pages → PDFIngestionResult`) would remain unchanged. **[FUTURE TOPIC — not implemented in Phase 1.1]**
- **Follow-up:** *"What accuracy trade-offs exist with Tesseract vs. a vision LLM for OCR?"* — Tesseract is free and fast but struggles with complex fonts/layouts; vision LLMs are more accurate but add API cost and latency.

**Q: How would you extract tables and mathematical equations from PDFs?**
- **Answer:** Plain `get_text("text", sort=True)` does not understand table structure — it extracts all text in positional order, which may interleave column text. Options: `page.find_tables()` (PyMuPDF's table detection API), `pdfplumber` (richer table extraction), or converting to Markdown via `pymupdf4llm` which uses block-layout heuristics. For equations (LaTeX), no PDF library recovers LaTeX source; equations are typically extracted as rendered text strings or images, requiring a vision model (e.g., Nougat) for formula recognition. **[FUTURE TOPIC — not tested or implemented in Phase 1.1]**
- **Follow-up:** *"Would you replace PyMuPDF or augment it?"* — Augment for most cases; replace internals behind the same `extract_pdf_pages` interface so callers are unaffected.

**Q: How would you improve extraction from multi-column layouts?**
- **Answer:** `sort=True` in PyMuPDF sorts text blocks by y-coordinate then x-coordinate, which can interleave columns incorrectly on two-column academic papers. Improvements: use `page.get_text("blocks")` or `"dict"` to get bounding boxes, cluster blocks by x-position into columns, sort each column top-to-bottom, then join columns left-to-right. Alternatively, `pymupdf4llm` applies column-aware Markdown conversion. This post-processing would live in `_clean_page_text()` or a new `src/ml_compass/preprocessing/` module. **[FUTURE TOPIC]**
- **Follow-up:** *"How would you test this?"* — Create a synthetic two-column PDF in `tmp_path` using PyMuPDF's block positioning API and assert column text order.

**Q: What are the fundamental limitations of text extraction from PDFs?**
- **Answer:**
  1. **Scanned/image PDFs:** No embedded text stream → `NoExtractableTextError` (OCR required).
  2. **Password-protected PDFs:** `needs_pass=True` → `EncryptedPDFError` (password or decryption library needed).
  3. **Complex layouts:** Multi-column papers, mathematical formulas, figures with embedded text — not reliably reconstructed in reading order by plain `get_text("text")`.
  4. **Font encoding issues:** Some PDFs use custom glyph encodings; characters may extract as garbled symbols or question marks.
  5. **Rotated/skewed pages:** Text coordinates may be inverted; `sort=True` does not reorient.
  - In Phase 1.1, only cases 1 and 2 have explicit error handling; 3–5 are known limitations not yet tested with real-world documents.
- **Follow-up:** *"How would you detect font encoding issues automatically?"* — Check for high proportions of non-ASCII or non-printable characters in extracted text and flag the page for review.

**Q: Why is resource cleanup important and how is it guaranteed in our implementation?**
- **Answer:** PyMuPDF's `Document` object wraps a C-level MuPDF context. If `document.close()` is not called, the underlying C memory and file handle are not released until garbage collection (which is non-deterministic in CPython and absent in PyPy). In a batch ingestion scenario processing thousands of PDFs, leaked handles cause file descriptor exhaustion (`OSError: [Errno 24] Too many open files`). ML Compass guarantees cleanup via `try ... finally: document.close()` in `pdf_loader.py` — `close()` is called whether extraction succeeds, `EncryptedPDFError` is raised mid-check, `InvalidPDFError` from a corrupted page, or an unexpected `TypeError`.
- **Example test:** `test_extract_pdf_closes_document_on_success_and_on_error` and `test_extract_pdf_propagates_unexpected_programming_errors_and_closes_doc` verify `close()` via `TrackedDocument` and `BrokenPageDocument` monkeypatching.
- **Follow-up:** *"Would a context manager (`with pymupdf.open(...) as doc`) be better?"* — Yes; it is equivalent and more idiomatic. `try...finally` was used to keep error-raising logic inside the same `try` block for clarity.

**Q: How would you test ingestion reliably for thousands of documents at scale?**
- **Answer:**
  1. **Property-based testing:** Use `hypothesis` to generate random byte sequences and assert that `extract_pdf_pages` never raises an unexpected exception — only `PDFIngestionError` subclasses or returns a valid `PDFIngestionResult`.
  2. **Parametrised fixtures:** `@pytest.mark.parametrize` over a directory of diverse real PDFs (academic papers, scanned books, presentations) with known expected outputs.
  3. **Performance benchmarks:** Use `pytest-benchmark` or `timeit` to track extraction throughput (pages/second) across PyMuPDF versions.
  4. **Fault injection:** Monkeypatch `pymupdf.open` to raise `OSError` after N calls, verify `close()` is always invoked and no descriptors leak.
  5. **CI pipeline:** Run the full 39-test suite on every commit with coverage reporting (`pytest --cov=src/ml_compass`). **[FUTURE TOPIC — not yet implemented]**
- **Follow-up:** *"What's the biggest risk when testing with real PDFs?"* — Committing large binary files to Git. Use `git-lfs` or fetch test assets from a private bucket at CI time.

---

## 17. Technology Alternatives and Trade-Offs

### Implemented Choices vs. Alternatives
- **Q: Why choose `PyMuPDF` over `PyMuPDF4LLM`, `pdfplumber`, or `Unstructured` for Phase 1.1?**
  - **Answer:** `PyMuPDF` is fast, lightweight, already in `requirements.txt`, and gives direct page-level control (`needs_pass`, `is_pdf`, `get_text("text", sort=True)`). `PyMuPDF4LLM` adds Markdown formatting opinions better evaluated during chunking; `pdfplumber` is slower though strong for complex tables; `Unstructured` brings heavier multi-format dependencies than Phase 1.1 requires.
- **Q: Why Streamlit for the UI instead of React + FastAPI right now?**
  - **Answer:** Streamlit enables rapid Python-native prototyping and headless `AppTest` verification while keeping domain logic cleanly decoupled in `src/ml_compass/` so a separate API/frontend could still be introduced later.

### Future Choices `[FUTURE TOPICS]`
- **Q `[FUTURE]`: Why `ChromaDB` for local vector storage vs. FAISS or a managed cloud vector DB?**
  - **Answer:** ChromaDB provides built-in metadata filtering (`source`, `page_number`) and local disk persistence (`storage/`) with minimal setup, whereas FAISS only stores raw vectors without built-in metadata filtering and managed DBs add external cloud dependencies.

---

## 18. Phase 1.2 — Text Preprocessing and Chunking Q&A

### Basic
- **Q: Why does ML Compass normalize extracted text conservatively (`normalize_text`) instead of lowercasing and stripping all punctuation?**
  - **Answer:** Technical ML documents rely on case (`X_train`, `y_pred`, `ReLU`, `BERT`), punctuation, hyphens (`gradient-based`), and mathematical symbols (`θ`, `α`, `f(x)`). `normalize_text()` in `src/ml_compass/chunking/text_preprocessor.py` only cleans extraction noise (`\r\n`/`\r`, `\u00a0` non-breaking spaces, repeated horizontal spaces/tabs, `3+` blank lines) while preserving semantic content.
- **Q: What are the default `chunk_size` and `chunk_overlap` in `chunk_pages()`, and why use overlap?**
  - **Answer:** `chunk_size=1500` characters and `chunk_overlap=200` characters. Overlap repeats tail context from chunk `N` at the start of chunk `N+1` so ideas spanning a split boundary are not cut off during retrieval.

### Intermediate
- **Q: Why does `chunk_pages()` process each `ExtractedPage` independently and reset `chunk_index` to `1` per page?**
  - **Answer:** Never merging across pages guarantees every `TextChunk` has unambiguous `(source, page_number)` provenance for exact page citations in Phase 3. Resetting `chunk_index` per page makes chunk identifiers deterministic within each page.
- **Q: How does `text_chunker.py` choose split boundaries, and when does it fall back to a hard cut?**
  - **Answer:** `_find_split_position()` searches backwards within `window = text[start:end]` in priority order: paragraph (`\n\n`) → line (`\n`) → sentence (`". "`, `"! "`, `"? "`) → whitespace (`" "`) → hard cut at `len(window)` if no natural boundary exists (e.g., a continuous token with no spaces).
- **Q: How did we prevent overlapping chunks from starting mid-word (e.g., `odel` instead of `model`)?**
  - **Answer:** `_align_overlap_start()` adjusts `candidate = end - chunk_overlap` backwards to the start of the containing word (when `pos > start`), falling back safely to forward whitespace or `candidate` for continuous tokens without spaces. `end = min(start + chunk_size, length)` still enforces `chunk_size` strictly.

### Advanced Follow-up
- **Q: Why did Phase 1.2 choose character-based chunking over token-based chunking, and when would you revisit that choice?**
  - **Answer:** Character-based chunking requires zero external tokenizer dependencies and avoids coupling to a specific model before Phase 2 selects the embedding model. Once Sentence Transformers / ChromaDB and RAG evaluation (Hit Rate@k, MRR, faithfulness) are in place, chunk size/overlap or token-aware splitting can be tuned empirically.

---

## 19. Phase 2 — Embeddings and Persistent Vector Store Q&A

### Basic
- **Q: What are sentence embeddings, and what model/dimensions does ML Compass use in Phase 2?**
  - **Answer:** Sentence embeddings map text into fixed-length dense vectors where semantically similar texts lie close together. ML Compass uses `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384` dimensions, `float32`, `512` max word-piece tokens, `cpu` default) wrapped in `SentenceTransformerEmbedder`.
- **Q: Why normalize embeddings (`normalize_embeddings=True`) when using cosine distance?**
  - **Answer:** L2-normalizing vectors to unit length makes cosine similarity invariant to vector magnitude and numerically identical to the dot product, ensuring consistent distance ranking across chunks and queries.

### Intermediate
- **Q: Why does `SentenceTransformerEmbedder` load the model lazily and support `model=` injection?**
  - **Answer:** Lazy loading inside `_get_model()` avoids importing `sentence_transformers` or downloading weights on module import. Optional `model=` injection lets the `12` unit tests verify shapes, `InputTooLongError`, and `InvalidEmbeddingError` offline in `0.07s`.
- **Q: Why does `ChromaVectorStore` use external embeddings (`embedding_function=None`) and deterministic chunk IDs (`{source}::p{page_number}::c{chunk_index}`)?**
  - **Answer:** Supplying vectors from `SentenceTransformerEmbedder` ensures documents and queries share the exact same model, normalization, and token-length validation (`get_embedding_dimension()`). Deterministic IDs make `upsert_chunks()` idempotent—re-ingesting a file updates records instead of duplicating them—while collection metadata (`CollectionCompatibilityError`) prevents mixing incompatible models or dimensions.

### Advanced Follow-up
- **Q: Why is a passing 4-chunk ChromaDB persistence test not the same as retrieval-quality evaluation?**
  - **Answer:** Embedding 4 chunks, searching, closing, and reopening `ChromaVectorStore` proves end-to-end persistence and API integration, not that `multi-qa-MiniLM-L6-cos-v1` ranks technical ML queries accurately. Retrieval quality requires a labeled evaluation set measuring Hit Rate@k, MRR, and Recall@k (planned for Phase 3+).

---

## 20. Phase 3.1 — Dense Retrieval Service Q&A

### Basic
- **Q: How does `DenseRetriever` process a user query without duplicating embedding or database logic?**
  - **Answer:** `DenseRetriever` accepts injected `SentenceTransformerEmbedder` and `ChromaVectorStore` instances, validates `query`, `top_k`, and optional `source`, calls `embedder.embed_query(query)` once, forwards the vector to `vector_store.search()`, and wraps each hit in a one-indexed `RetrievedChunk`.
- **Q: What is the difference between `distance` and `similarity_score` in `RetrievedChunk`?**
  - **Answer:** `distance` is the cosine distance returned by ChromaDB (smaller = closer match), while `similarity_score = 1.0 - distance` is a derived cosine similarity—not a probability or calibrated confidence score.

### Intermediate
- **Q: How does `DenseRetriever` support `top_k` and `source` metadata filtering, and how are `TextChunk` provenance fields preserved?**
  - **Answer:** `retrieve()` validates `top_k` (`int > 0`, rejecting `bool`) and forwards `where={"source": source}` when `source` is provided (or `where=None` otherwise). Each `RetrievedChunk` embeds the original `TextChunk` reconstructed from ChromaDB metadata, preserving `source`, `page_number`, and `chunk_index`.
- **Q: Why does `RetrievedChunk.__post_init__()` check `math.isclose()`, reject booleans, and catch `OverflowError`?**
  - **Answer:** In Python, `bool` subclasses `int` (`isinstance(True, Real)` is `True`), and huge integers like `10**400` raise `OverflowError` on `float()`. Checking `not isinstance(v, bool)`, catching `OverflowError` into a field-specific `ValueError`, checking `math.isfinite()`, and validating `math.isclose(..., rel_tol=1e-9, abs_tol=1e-9)` prevents corrupt scores from reaching downstream RAG prompts.

### Advanced Follow-up
- **Q: Why is retrieval-quality evaluation (Phase 3.2) kept separate from `DenseRetriever` (Phase 3.1)?**
  - **Answer:** Keeping `DenseRetriever` focused on clean, deterministic runtime retrieval allows Phase 3.2 to benchmark `DenseRetriever` (and future hybrid/reranked retrievers) against curated query sets using `Hit Rate@k`, `MRR`, and `Recall@k` without polluting production retrieval code with test harnesses or premature similarity thresholds.

---

## 21. Phase 3.2 — Retrieval Evaluation & Controlled Benchmark Q&A

### Basic
- **Q: What do Precision@K, Recall@K, MRR@K, and Hit Rate@K measure in `src/ml_compass/evaluation/`?**
  - **Answer:** `Precision@K` measures the fraction of the top-`K` slots that are relevant (`unique_hits / K`); `Recall@K` measures the fraction of all labeled relevant chunks found in top-`K`; `MRR@K` averages `1 / first_relevant_rank` across queries; and `Hit Rate@K` measures the fraction of queries with at least one relevant chunk in top-`K`.
- **Q: Why did `Precision@3` (`0.3333`) drop to `Precision@5` (`0.2000`) in our controlled benchmark even though `Recall`, `MRR`, and `Hit Rate` were all `1.0000`?**
  - **Answer:** Each of the 12 queries in `data/evaluation/retrieval_benchmark.json` has exactly one labeled relevant chunk. Retrieving it at rank `1` yields `1/3 = 0.3333` at `K=3` and `1/5 = 0.2000` at `K=5`—a mathematical consequence of `K` increasing when only 1 relevant chunk exists, not a retrieval failure.

### Intermediate
- **Q: How does `retrieval_metrics.py` handle duplicate retrieved IDs and fewer-than-K results?**
  - **Answer:** `dict.fromkeys(top_k)` deduplicates repeated IDs so Precision@K and Recall@K never reward the same chunk twice, while MRR@K still uses the original 1-indexed rank of the first relevant hit. When fewer than `K` results are returned, `precision_at_k` still divides by `K` (not `len(retrieved)`).
- **Q: How does `scripts/run_retrieval_benchmark.py` avoid polluting `storage/chroma/`?**
  - **Answer:** It creates `ChromaVectorStore` inside `tempfile.TemporaryDirectory()` and closes it in a `try...finally` block, keeping the project's persistent `storage/chroma/` untouched.

### Advanced Follow-up
- **Q: Why is `1.0000` Recall/MRR on our 28-chunk synthetic benchmark not sufficient to declare production retrieval quality solved?**
  - **Answer:** A 28-chunk synthetic corpus has clean boundaries and focused definitions. Real ML PDFs introduce noisy extraction, multi-page derivations, tables, and ambiguous terminology—requiring real-document evaluation sets before deciding whether hybrid retrieval or reranking is needed.

---

## 22. Phase 3.3 — Gemini Grounded Q&A & End-to-End RAG Integration Q&A

### Basic
- **Q: How does ML Compass's end-to-end backend RAG pipeline work across Phases 1–3?**
  - **Answer:** PDFs are validated and extracted page-by-page (`ingestion/`), normalized and split per page into `TextChunk`s (`chunking/`), embedded via `SentenceTransformerEmbedder` (`embeddings/`), persisted in `ChromaVectorStore` (`vector_store/`), queried by `DenseRetriever` (`retrieval/`), and answered by `GroundedRAGService` + `GeminiAnswerGenerator` (`generation/`) returning `GroundedAnswer` with verified `SourceCitation`s.
- **Q: Why separate `DenseRetriever`, `RetrievalEvaluator`, `GeminiAnswerGenerator`, and `GroundedRAGService`?**
  - **Answer:** Each layer has a single responsibility and clean dependency-injection boundaries, allowing offline unit testing with fakes/spies, independent retrieval benchmarking, and swapping the LLM or retriever without rewriting the rest of the pipeline.

### Intermediate
- **Q: How do grounded prompting and `GroundedAnswer` protect against prompt injection and fabricated citations?**
  - **Answer:** `SYSTEM_INSTRUCTION` instructs Gemini to treat retrieved text as untrusted reference material (not instructions) and cite only `[S1]`, `[S2]` markers. `_parse_citations()` and `GroundedAnswer.__post_init__()` reject uncited non-abstentions, unknown/malformed/duplicate markers, and any `SourceCitation` whose `chunk_id`, `source`, `page_number`, or `chunk_index` mismatches `retrieved_chunks`.
- **Q: How does abstention work in `GroundedRAGService` and `GeminiAnswerGenerator`?**
  - **Answer:** If `DenseRetriever.retrieve()` returns `()`, `GroundedRAGService` immediately returns an abstention `GroundedAnswer` (`is_abstention=True`, `citations=()`) without calling Gemini. If Gemini responds with `INSUFFICIENT_CONTEXT:`, `GeminiAnswerGenerator` returns `is_abstention=True` with empty citations.
- **Q: How are transient Gemini HTTP errors retried without retrying invalid API keys or bad requests?**
  - **Answer:** `GeminiAnswerGenerator._build_http_options()` configures `google.genai.types.HttpRetryOptions` with `attempts=3`, exponential backoff (`exp_base=2.0`, `initial_delay=0.5`, `max_delay=4.0`, `jitter=0.5`), and `http_status_codes=[408, 429, 500, 502, 503, 504]`—retrying transient failures like `503` while failing fast on `400`, `401`, and `403`.

### Advanced Follow-up
- **Q: Why did QA wrap `run_rag_smoke_test()` in an outer `try/finally`, and why do we run both mocked integration tests and a manual live API smoke test?**
  - **Answer:** An outer `try/finally` guarantees `generator.close()` and `store.close()` run even if PDF extraction, embedding, or ChromaDB setup fails mid-way, without masking the original exception. Mocked integration tests (`tests/integration/`, `tests/unit/generation/`) run fast and deterministically in CI without network or secrets, whereas the manual live smoke script (`python -m scripts.run_rag_integration_smoke`) verifies real `.env` configuration and actual `gemini-3.8-flash` API behavior.

---

## 23. Phase 4 — Streamlit UI, Document Identity, Legacy Migration & Latency Optimization Q&A

### Basic
- **Q: How does ML Compass identify uploaded PDFs and prevent duplicate chunks on re-upload?**
  - **Answer:** `compute_document_id()` computes a SHA-256 hash over the sanitized filename and PDF bytes. Before extracting or embedding, `index_pdf_bytes()` calls `vector_store.has_document(document_id)` and skips redundant indexing if that exact `(filename, bytes)` pair is already present.
- **Q: How does the UI keep Knowledge Base status persistent across browser refreshes?**
  - **Answer:** `app.py` reads `list_indexed_documents()` and `count()` directly from the persistent `ChromaVectorStore` (`storage/chroma/`), rather than relying on `st.session_state`. **Clear Chat** clears only `st.session_state["chat_messages"]`.

### Intermediate
- **Q: How are same-filename documents with different contents and legacy records without `document_id` handled?**
  - **Answer:** Same-filename uploads with different bytes produce distinct SHA-256 `document_id`s and coexist cleanly (`notes.pdf · a1b2c3d4`). Legacy chunks without `document_id` are migrated idempotently in-place via `collection.update(ids=..., metadatas=...)` to `legacy:<sha256(source)>` with `is_legacy=True`, preserving chunk IDs, text, and embeddings while allowing independent `document_id` filtering.
- **Q: Why did Q&A requests initially take `24–31s` on `gemini-3.6-flash`, and how was it diagnosed and reduced to `~5–6s`?**
  - **Answer:** Instrumenting every stage with `time.perf_counter()` showed retrieval and prompt assembly took `~5ms`, whereas `gemini-3.6-flash` generated `701` default `thoughts` tokens (`22–30s`) and cold offline `SentenceTransformer` loads spent `73.25s` in HuggingFace Hub retries. Adding `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)`, local-first `local_files_only=True` loading, and `_legacy_migrated` scan skipping cut local Q&A latency to `~5–6s`.

### Advanced Follow-up
- **Q: What did manual 50-page testing reveal about dense retrieval precision, and how would you address it in Phase 5?**
  - **Answer:** On a 50-page PDF, the answer combined Pages `4`–`5` and cited Page `38` for preprocessing even though Page `6` had a more direct explanation. Next-phase improvements include hybrid lexical + dense retrieval, cross-encoder reranking, and real-document evaluation benchmarks.
