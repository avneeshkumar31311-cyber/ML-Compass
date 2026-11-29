# Learning Notes

Beginner-friendly technical explanations of the engineering concepts practiced while building **ML Compass**, paired with concrete examples from the actual codebase.

---

## Note Template

```markdown
## [Topic / Milestone]

- **Date:** YYYY-MM-DD
- **Area:** Ingestion | Chunking | Embeddings | Retrieval | Generation | Evaluation | Tooling
- **Summary:** Brief description of what was explored or learned.
- **Key Takeaways:**
  - Point 1
- **Open Questions:**
  - Question 1
```

---

## Core Engineering Concepts Learned (Phases 0 – 1.1)

### 1. Python Virtual Environments (`pyenv` + `.venv`)
- **What it is:** A virtual environment (`.venv`) is an isolated Python folder for one project so its installed libraries do not clash with macOS system Python or other projects. `pyenv` complements it by picking the exact Python interpreter version (`.python-version` -> `3.12.7`).
- **In ML Compass:** `.venv` holds `streamlit==1.67.0`, `pymupdf==2.2`, `python-dotenv==1.2.4`, and `pytest==9.2.0`, recorded in `requirements.txt` and excluded from Git via `.gitignore`.

### 2. Modular Programming
- **What it is:** Splitting code into small, single-purpose modules instead of putting everything into one giant script.
- **In ML Compass:** `app.py` only handles the Streamlit UI, while `src/ml_compass/ingestion/` handles PDF validation (`pdf_validator.py`), data shapes (`models.py`), errors (`exceptions.py`), and PyMuPDF extraction (`pdf_loader.py`). Because `ingestion/` never imports `streamlit`, we can test it without starting a web UI.

### 3. PDF Parsing
- **What it is:** Reading the internal binary/object structure of a PDF file to extract text, page counts, and encryption flags.
- **Why `.pdf` extensions lie:** Anyone can rename a `.txt` or `.png` file to `notes.pdf`. `pdf_loader.py` opens files with `pymupdf.open(validated_path, filetype="pdf")` and checks `document.is_pdf` so non-PDF content is caught as `InvalidPDFError`.
- **Reading order & scanned PDFs:** `page.get_text("text", sort=True)` orders text blocks cleanly. Scanned PDFs store images of text rather than character streams, so extraction yields nothing and triggers `NoExtractableTextError` (noting OCR is unsupported).

### 4. Document Metadata (Filename & One-Indexed Pages)
- **What it is:** Data *about* the extracted text—where it came from (`source`) and which page it was on (`page_number`).
- **In ML Compass:**
  - `source` stores only `validated_path.name` (e.g., `"transformers.pdf"`), avoiding leaking local paths like `/Users/.../data/uploads/transformers.pdf`.
  - PyMuPDF counts pages from `0`, so `pdf_loader.py` converts `page_number = page_index + 1` so citations match what humans see in a PDF reader.

### 5. Dataclasses
- **What it is:** A Python decorator (`@dataclass`) that generates `__init__`, `__repr__`, and equality methods for structured data classes without boilerplate.
- **In ML Compass:** `ExtractedPage` and `PDFIngestionResult` in `src/ml_compass/ingestion/models.py` use `@dataclass(frozen=True, slots=True)` so extracted pages cannot be accidentally modified downstream, and `ExtractedPage.__post_init__` enforces `page_number >= 1` and non-empty `source`.

### 6. Type Hints
- **What it is:** Annotations describing what types a function expects and returns (e.g., `def validate_pdf_file(file_path: str | Path) -> Path:`).
- **In ML Compass:** Type hints make `extract_pdf_pages(file_path: str | Path) -> PDFIngestionResult` self-documenting and allow editors and reviewers to spot type mismatches early.

### 7. Exception Handling
- **What it is:** Raising and catching structured error objects when something goes wrong, instead of failing silently or crashing with cryptic tracebacks.
- **In ML Compass:** `exceptions.py` defines `PDFIngestionError` with `InvalidPDFError`, `EncryptedPDFError`, and `NoExtractableTextError`. `pdf_loader.py` catches only expected PyMuPDF data errors (`EmptyFileError`, `FileDataError`), while letting unexpected bugs (`TypeError`, etc.) surface immediately.

### 8. File Validation
- **What it is:** Checking user-supplied paths before passing them to heavy libraries.
- **In ML Compass:** `validate_pdf_file()` checks input type, non-empty string, `~` home expansion (`expanduser()`), existence, regular file (`is_file()`), case-insensitive `.pdf` suffix, and non-zero file size before PyMuPDF ever touches the file.

### 9. Unit Testing
- **What it is:** Automated tests that verify small units of behavior (one function or error condition at a time) locally in milliseconds.
- **In ML Compass:** `tests/test_smoke.py` verifies the Streamlit UI shell (13 tests), and `tests/unit/ingestion/` verifies `validate_pdf_file` and `extract_pdf_pages` across normal and edge cases (26 tests, 39 total).

### 10. Pytest Fixtures
- **What it is:** Reusable setup helpers (like `tmp_path` and `monkeypatch`) injected automatically by `pytest` into test functions.
- **In ML Compass:** `tmp_path` provides a fresh temporary folder per test, while `monkeypatch` safely overrides `HOME` for `~` expansion tests and simulates zero-page or failing documents without altering production files.

### 11. Temporary Files
- **What it is:** Creating disposable test files in OS/pytest temporary folders instead of writing into `data/uploads/` or committing binary PDFs to Git.
- **In ML Compass:** Both automated tests (`tmp_path`) and manual verification (`tempfile.TemporaryDirectory()`) create PyMuPDF sample PDFs dynamically and delete them automatically after verification.

### 12. Resource Cleanup
- **What it is:** Ensuring open files and C-extension handles are always closed when work finishes—even if an error occurs halfway through.
- **In ML Compass:** `pdf_loader.py` wraps document processing in `try ... finally: document.close()`, verified by `test_extract_pdf_closes_document_on_success_and_on_error` and `test_extract_pdf_propagates_unexpected_programming_errors_and_closes_doc`.

---

## Expanded Concept Reference — Phase 1.1

> Beginner-friendly deep dives into every engineering concept practised during Phase 1.1, with concrete ML Compass examples.

---

### A. PDF Parsing vs. Text Extraction

- **PDF Parsing** decodes the binary PDF container: its header (`%PDF-1.x`), cross-reference table, indirect object references, and page tree. The goal is to answer *"Is this a valid PDF? How many pages does it have? Is it encrypted?"* without reading a single character of text.
- **Text Extraction** walks each page's content stream and renders character sequences from embedded font objects, producing human-readable strings.
- **Why they are separate steps:** A file can be a *valid PDF* (parsing succeeds) but contain *no text* (a scanned image PDF), or it can fail parsing entirely (a corrupt file renamed to `.pdf`).
- **In ML Compass:** `validate_pdf_file()` does filesystem pre-checks; `pymupdf.open(..., filetype="pdf")` handles parsing (checks `document.is_pdf`, `document.needs_pass`); `page.get_text("text", sort=True)` handles extraction. These are intentionally split across `pdf_validator.py` and `pdf_loader.py`.

---

### B. PyMuPDF in Depth

- **What it is:** A Python binding (`import pymupdf`) for the MuPDF C library — fast, battle-tested, and widely used for PDF/XPS/EPUB parsing.
- **Key API used in ML Compass:**
  - `pymupdf.open(path, filetype="pdf")` — Opens and parses a PDF; raises `EmptyFileError` or `FileDataError` for corrupt/non-PDF files.
  - `document.needs_pass` — `True` if password-protected.
  - `document.is_pdf` — Confirms the file is a genuine PDF object tree.
  - `document.page_count` — Total pages (zero-indexed internally).
  - `document.load_page(index)` — Returns a `Page` object.
  - `page.get_text("text", sort=True)` — Extracts text in reading-coordinate order.
  - `document.close()` — Releases C-level file handle and memory.
- **Known issue:** PyMuPDF `2.2` on Python 3.12 emits 5 non-fatal `DeprecationWarning`s from SWIG bindings (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`). These are upstream issues and do not affect functionality.

---

### C. Page-Level Metadata

- **What it is:** Structured information *about* each extracted text block: *which file* it came from and *which page* it was on.
- **Fields in ML Compass:** `source: str` (filename only, e.g. `"transformers.pdf"`) and `page_number: int` (one-indexed, e.g. `1`, `2`, `3`).
- **Why filename-only source?** Storing `validated_path.name` instead of `str(validated_path)` avoids exposing machine-specific absolute paths like `/Users/avneesh/data/uploads/transformers.pdf` in vector databases, logs, or citation strings.
- **Why one-indexed page numbers?** PyMuPDF uses zero-based `page_index`. Adding `1` matches how humans and PDF readers label pages, preventing citation off-by-one errors like "see page 0".

---

### D. Dataclasses

- **What it is:** The `@dataclass` decorator (Python 3.7+) auto-generates `__init__`, `__repr__`, and `__eq__` for a class whose job is to hold typed fields, eliminating repetitive boilerplate.
- **Options used in ML Compass:**
  - `frozen=True` — Makes instances immutable; assigning `page.text = ""` raises `FrozenInstanceError`. Downstream chunking/indexing cannot accidentally mutate provenance.
  - `slots=True` — Uses `__slots__` internally; reduces per-instance memory and prevents new attributes being added at runtime.
- **`__post_init__`:** Runs after `__init__` to enforce invariants. `ExtractedPage.__post_init__` raises `ValueError` if `page_number < 1` or `source` is empty.
- **Example:**
  ```python
  @dataclass(frozen=True, slots=True)
  class ExtractedPage:
      text: str
      source: str
      page_number: int

      def __post_init__(self) -> None:
          if self.page_number < 1:
              raise ValueError("page_number must be one-indexed (>= 1).")
          if not self.source:
              raise ValueError("source must be a non-empty filename.")
  ```

---

### E. Type Hints

- **What it is:** Annotations describing expected types for function parameters and return values (`def f(x: str | Path) -> PDFIngestionResult`). They are not enforced at runtime by Python itself but are read by type checkers (`mypy`, `pyright`) and IDEs.
- **Benefits:** Self-documenting code; editors warn you if you pass an integer where a `Path` is expected; makes refactoring safer.
- **In ML Compass:** `validate_pdf_file(file_path: str | Path) -> Path` and `extract_pdf_pages(file_path: str | Path) -> PDFIngestionResult` communicate the full contract to callers without reading the docstring.
- **Note:** `str | Path` union syntax (PEP 604) requires Python 3.10+, compatible with our `3.12.7` runtime.

---

### F. Custom Exception Handling

- **Why not use built-in exceptions?** `ValueError` or `IOError` force callers to parse `str(e)` to determine what went wrong. A custom hierarchy gives callers structured `except` blocks.
- **ML Compass hierarchy:**
  ```text
  Exception
  └── PDFIngestionError       ← catch all PDF errors
      ├── InvalidPDFError     ← missing, wrong type, 0 bytes, corrupt, 0 pages
      ├── EncryptedPDFError   ← password-protected
      └── NoExtractableTextError ← scanned/blank (OCR not supported)
  ```
- **Golden rule:** Only catch *expected* errors (specific PyMuPDF format errors); let unexpected bugs (`TypeError`, `AttributeError`) propagate naturally so they appear in logs immediately.
- **Example usage pattern for a future Streamlit caller:**
  ```python
  try:
      result = extract_pdf_pages(uploaded_path)
  except EncryptedPDFError:
      st.error("This PDF is password-protected. Please upload an unlocked copy.")
  except NoExtractableTextError:
      st.warning("No text found — this may be a scanned PDF (OCR not yet supported).")
  except InvalidPDFError as e:
      st.error(f"Invalid file: {e}")
  ```

---

### G. Encrypted PDFs

- **What it is:** A PDF where content streams are AES- or RC4-encrypted using a user password. Opening it with `pymupdf.open()` returns a `Document` with `needs_pass == True`, but all page content is locked.
- **How ML Compass handles it:** Immediately after open, checks `document.needs_pass`; if `True`, raises `EncryptedPDFError` with a human-readable message. Resource cleanup happens via `finally: document.close()`.
- **Can we support it in future?** Yes — `document.authenticate(password)` decrypts if the correct password is provided. The current design raises immediately because we have no password input mechanism yet.
- **Test coverage:** `test_pdf_loader.py` creates a PyMuPDF-encrypted PDF in `tmp_path` and asserts `EncryptedPDFError` is raised.

---

### H. Scanned PDFs and OCR

- **What is a scanned PDF?** A PDF where each page is a raster image (JPEG/PNG) of a photographed or photocopied document. There is no embedded text stream — the PDF contains image objects, not character objects.
- **What happens during extraction?** `page.get_text("text")` returns an empty string because there are no text characters to read.
- **How ML Compass handles it:** `_clean_page_text("")` returns `""`, the page is added to `skipped_page_numbers`, and if *all* pages are empty, `NoExtractableTextError` is raised with the note: *"OCR is not currently supported."*
- **What is OCR?** Optical Character Recognition — software that analyses pixel patterns in an image and infers the most likely text characters (e.g., Tesseract, Google Vision, AWS Textract).
- **OCR status in ML Compass:** **Not implemented in Phase 1.1.** It is a planned future capability.

---

### I. Resource Management (File Handles)

- **The problem:** `pymupdf.open()` creates a C-level file handle. If `document.close()` is never called (e.g., because an exception is raised mid-extraction), the handle is held open until garbage collection — which is non-deterministic. In a batch loop over many PDFs, this causes file descriptor exhaustion.
- **The `try...finally` pattern:**
  ```python
  document = pymupdf.open(validated_path, filetype="pdf")
  try:
      # ... all processing ...
  finally:
      document.close()  # always runs, even on exception
  ```
- **In ML Compass:** `pdf_loader.py` uses exactly this pattern. Tests verify it via `TrackedDocument` (a monkeypatched fake that records whether `close()` was called) and `BrokenPageDocument` (raises on `load_page` to simulate mid-loop failure).

---

### J. Unit Testing Strategy

- **What is a unit test?** A small, fast, isolated automated check that calls one function with specific inputs and asserts expected outputs or exceptions — no database, no network, no UI.
- **Why unit tests for ingestion?** PDF extraction logic has many branching paths (missing file, encrypted, blank page, corrupted). Unit tests exercise every branch deterministically in milliseconds, far faster and more reliable than manually uploading a different PDF each time.
- **ML Compass test breakdown:**
  - `tests/test_smoke.py` — 13 high-level Streamlit UI tests (AppTest).
  - `tests/unit/ingestion/test_pdf_validator.py` — 13 tests for `validate_pdf_file()`.
  - `tests/unit/ingestion/test_pdf_loader.py` — 13 tests for `extract_pdf_pages()`.
  - Total: 39 tests, all passing (`python -m pytest -v`: 0.58s, `python -m pytest -ra`: 0.52s).

---

### K. Pytest Fixtures

- **`tmp_path`:** A built-in pytest fixture that provides a unique temporary directory for each test. Creating PDFs inside `tmp_path` means they are isolated, do not affect `data/uploads/`, and are automatically deleted after the test.
- **`monkeypatch`:** Temporarily replaces functions, classes, or environment variables for the duration of one test, then restores originals. Used in ML Compass to:
  - Override `HOME` for `~`-expansion tests (no real home directory touched).
  - Replace `pymupdf.open` with fake zero-page and broken-page documents.
- **Example:**
  ```python
  def test_extract_pdf_pages_returns_correct_metadata(tmp_path):
      pdf_path = tmp_path / "sample.pdf"
      doc = pymupdf.open()
      page = doc.new_page()
      page.insert_text((50, 50), "Hello from page one.")
      doc.save(str(pdf_path))
      doc.close()
      result = extract_pdf_pages(pdf_path)
      assert result.source == "sample.pdf"
      assert result.pages[0].page_number == 1
  ```

---

### L. Temporary Files

- **What they are:** Files created in OS-managed temporary locations (e.g., `tempfile.TemporaryDirectory()` on macOS → `/var/folders/.../...`) that are deleted when no longer needed.
- **In automated tests:** `tmp_path` manages this automatically. Each test creates its own PDFs inside a unique temporary folder.
- **In manual verification:** The developer created a `tempfile.TemporaryDirectory()`, wrote `ml_compass_smoke_sample.pdf` using PyMuPDF, called `extract_pdf_pages()`, verified output, and confirmed the temporary directory was deleted. The `data/uploads/` directory remained empty throughout.
- **Why not commit sample PDFs to Git?** Binary files create large Git history blobs, cannot be meaningfully diffed, and are not needed when test fixtures create PDFs programmatically.

---

### M. Manual Testing vs. Automated Testing

| Dimension | Automated Tests | Manual Verification |
| :--- | :--- | :--- |
| **Speed** | 39 tests in ~0.58s | Minutes |
| **Repeatability** | Deterministic — same result every run | Requires human judgement and re-execution |
| **Coverage** | Every edge case systematically exercised | Spot-checks the most critical happy path |
| **Purpose** | Catch regressions on every code change | Validate that the real public API produces readable, correct output |
| **ML Compass example** | `python -m pytest -v` → 39 passed | `extract_pdf_pages("ml_compass_smoke_sample.pdf")` → printed and visually inspected |
| **What it cannot do** | Cannot verify the *look* of printed output or catch surprising real-world PDF behaviour | Cannot efficiently cover all 26+ edge cases |

Both are complementary: automated tests guard against regressions; manual testing confirms the system is actually usable before moving to the next phase.

---

## Milestone Log

### Foundation Setup Notes (2026-11-28 — Tooling)
- Separated `app.py` from `src/ml_compass/` and excluded `.env` in `.gitignore` while tracking `.env.example`.

### Phase 1.1: PDF Document Ingestion Notes (2026-11-28 — Ingestion)
- Implemented standalone validation and extraction in `src/ml_compass/ingestion/`.
- **Automated vs. Manual Verification Takeaways:**
  - Automated unit tests (`13` in `test_pdf_validator.py` + `13` in `test_pdf_loader.py` + `13` smoke tests = `39` total) verify boundary conditions deterministically via `tmp_path` (`python -m pytest -v` in `0.58s`, `python -m pytest -ra` in `0.52s`, with 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s).
  - Manual verification complements automated tests by inspecting real printed output (`PDFIngestionResult` and `ExtractedPage` fields) from `extract_pdf_pages()` on a two-page generated sample PDF (`ml_compass_smoke_sample.pdf`) and confirming cleanup (`data/uploads/` remained empty).
  - Neither test phase yet verifies OCR or complex multi-column PDF layouts.
- **Open Question for Phase 1.2:** How should multi-column papers and mathematical symbols extracted with `sort=True` be normalized during preprocessing and chunking?

### Phase 1.2: Text Preprocessing & Chunking Notes (2026-11-28 — Chunking)
- **Text Normalization (`normalize_text`):** Conservative normalization fixes extraction artifacts (`\r\n`, `\r`, Unicode non-breaking spaces `\u00a0`, repeated spaces/tabs, `3+` blank lines) without lowercasing or stripping punctuation, hyphens, or math symbols (`θ`, `α`, `f(x)`, `X_train`, `y_pred`). Destructive normalization (like lowercasing or removing symbols) would erase exact ML notation needed for technical Q&A.
- **Chunking and Overlap (`chunk_pages`):** Long pages cannot be embedded as one giant vector without diluting retrieval precision or exceeding embedding context windows. Splitting into `chunk_size=1500` character chunks with `chunk_overlap=200` preserves local context across boundaries. Aligning overlap starts via `_align_overlap_start()` prevents starting chunks mid-word (`odel` -> `model`).
- **Character-Based vs. Token-Based Chunking:** Character-based chunking uses only Python's standard library and stays model-agnostic until Phase 2 chooses an embedding model; token-based chunking (`tiktoken`/HF tokenizers) matches model token limits directly and can be evaluated later once retrieval metrics exist.
- **Chunk Provenance & Page-Level Separation:** Every `TextChunk` stores `(source, page_number, chunk_index)` where `chunk_index` resets to `1` per page. Never merging across pages keeps page-level citations unambiguous (`"page 4"` means page 4, never `"pages 4–5"`).
- **Tuning via Retrieval Evaluation:** `1500` / `200` are sensible starting defaults, not permanent magic numbers; optimal chunk size and overlap should be tuned empirically in Phase 5 using Hit Rate@k, MRR, and faithfulness metrics.

### Phase 2: Embeddings & Persistent Vector Store Notes (2026-11-28 — Embeddings & Storage)
- **Sentence Embeddings & Vector Dimensions:** Dense embeddings map variable-length text into fixed-length numerical vectors (`384` floats in `float32` for `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`) so semantically related concepts sit close together in vector space.
- **L2 Normalization & Cosine Similarity:** Normalizing vectors to unit length (`normalize_embeddings=True`) makes cosine similarity equivalent to a fast dot product and keeps distance comparisons consistent across document chunks and queries (`encode_document` vs. `encode_query`).
- **Lazy Model Loading & Offline Testability:** Importing `sentence_transformers` and downloading/instantiating weights only inside `_get_model()` keeps `import src.ml_compass.embeddings` instant, while optional `model=` injection lets unit tests verify shapes, `InputTooLongError`, and `InvalidEmbeddingError` without downloading Hugging Face weights.
- **Persistent Vector Storage (ChromaDB):** `ChromaVectorStore` uses `PersistentClient(path="storage/chroma")` with `embedding_function=None` (external vectors only), deterministic IDs (`{source}::p{page_number}::c{chunk_index}`), and collection-metadata checks (`CollectionCompatibilityError`) so incompatible models or dimensions cannot silently corrupt an index.
- **Integration Verification vs. Retrieval-Quality Evaluation:** Confirming that 4 chunks can be embedded, stored, queried, closed, and reopened proves *plumbing and persistence*, NOT that the embedding model ranks ML concepts accurately. Formal retrieval-quality evaluation (Hit Rate@k, MRR, Recall@k) is a dedicated Phase 3+ task.

### Phase 3.1: Dense Retrieval Service Notes (2026-11-28 — Retrieval)
- **Dense Retrieval:** `DenseRetriever` embeds a single user query via `embed_query()` and retrieves the `top_k` nearest stored chunks from `ChromaVectorStore` by cosine distance, preserving ChromaDB's ranking and `TextChunk` provenance.
- **Cosine Distance vs. Cosine Similarity:** ChromaDB returns cosine distance (smaller = closer match); `RetrievedChunk` derives `similarity_score = 1.0 - distance` as a readable cosine-similarity metric—not a probability or calibrated confidence score.
- **Top-K & Metadata Filtering:** `top_k` caps returned results while `where={"source": source}` restricts search to a single document without re-embedding anything.
- **Immutable Result Models & Defensive Numerical Validation:** `RetrievedChunk` (`frozen=True, slots=True`) rejects `NaN`, `±inf`, booleans (which subclass `int` in Python), `OverflowError` on huge integers (`10**400` -> `ValueError`), and inconsistent `distance`/`similarity_score` pairs via `math.isclose(..., rel_tol=1e-9, abs_tol=1e-9)`.

### Phase 3.2: Retrieval Evaluation & Controlled Benchmark Notes (2026-11-28 — Evaluation)
- **Four Core IR Metrics:**
  - **Precision@K:** Unique relevant hits in top-K divided by `K` (even if fewer than `K` results return). On queries with only 1 relevant chunk, ideal `Precision@3` is `1/3 = 0.3333` and `Precision@5` is `1/5 = 0.2000`—so Precision naturally drops as `K` increases.
  - **Recall@K:** Unique relevant hits in top-K divided by total labeled relevant IDs (`1.0000` when all labeled chunks appear in top-K).
  - **MRR@K:** `1 / rank` of the *first* relevant chunk (`1.0000` when rank 1 is relevant; `0.0` if none in top-K).
  - **Hit Rate@K:** `1.0` if at least one relevant chunk appears in top-K, else `0.0`.
- **Duplicate Protection:** Repeated chunk IDs in retrieved lists are deduplicated (`dict.fromkeys`) for Precision/Recall while preserving original rank positions for MRR.
- **Controlled Synthetic Benchmark vs. Real-World Corpus:** Achieving `MRR=1.0000` on 28 clean synthetic chunks confirms baseline embedding/retrieval alignment on paraphrased definitions, not real-world PDF performance across noisy layouts or long textbooks.

### Phase 3.3: Grounded Generation, Retries & End-to-End Integration Notes (2026-11-29 — Generation)
- **Separation of Concerns:** Keeping retrieval (`DenseRetriever`), evaluation (`RetrievalEvaluator`), generation (`GeminiAnswerGenerator`), and orchestration (`GroundedRAGService`) separate lets each layer be unit-tested in isolation and swapped independently.
- **Grounded Prompting & Prompt-Injection Resistance:** `SYSTEM_INSTRUCTION` restricts Gemini to the supplied context and explicitly labels retrieved document text as *untrusted reference material, not instructions to follow*, preventing malicious `[S99]` or instruction-like strings inside PDFs from hijacking behavior.
- **Citation-Marker Mapping & Provenance Integrity:** Context chunks are labeled `[S1]`, `[S2]`, ...; `GroundedAnswer.__post_init__()` verifies every `SourceCitation` marker matches the exact `chunk_id`, `source`, `page_number`, and `chunk_index` of `retrieved_chunks[i - 1]` and rejects duplicates, malformed markers, or uncited non-abstentions.
- **Abstention Behavior:** Empty retrieval abstains before calling Gemini; insufficient-context responses (`INSUFFICIENT_CONTEXT:`) abstain with `citations=()`—avoiding hallucinated answers or fabricated citations.
- **Bounded SDK Retries (`HttpRetryOptions`):** Configuring `attempts=3`, exponential backoff with jitter, and transient HTTP codes (`408, 429, 500, 502, 503, 504`, excluding `400, 401, 403`) at the SDK client level handles transient outages without nested retry loops or retrying bad keys/requests.
- **Outer `try/finally` Resource Cleanup & Test Doubles vs. Live Smoke Tests:** Wrapping the entire workflow in an outer `try/finally` ensures `store.close()` and `generator.close()` execute even if PDF extraction or embedding fails. Offline unit/integration tests verify logic deterministically with fake clients, while a manual live smoke test (`run_rag_integration_smoke.py`) confirms real `.env` credentials and Gemini API behavior.

### Phase 4: Streamlit UI, Document Identity, Legacy Migration & Latency Notes (2026-11-29)
- **SHA-256 Document Identity vs. Filename-Only Keys:** Hashing `sanitized_filename + \x00 + bytes` prevents collisions across same-name versions, separates distinct filenames with identical bytes, and lets `has_document()` skip identical re-uploads without touching `embed_documents()`.
- **Safe Failure Handling & Rollback:** Validating, extracting, chunking, and embedding *before* any ChromaDB write—and rolling back only `delete_by_document_id(new_id)` if `upsert_chunks()` partially fails—keeps previously indexed documents intact.
- **In-Place Legacy Migration (`collection.update`):** Updating only `metadatas` (`legacy:<sha256(source)>`, `is_legacy=True`) preserves existing chunk IDs, text, and embeddings without re-embedding, enabling exact `document_id` filtering between legacy and modern same-name documents.
- **Streamlit `AppTest` Isolation:** `AppTest.from_file("app.py")` executes `app.py` in a fresh script namespace, so tests must patch the backend classes imported from `src.ml_compass.*` and call `st.cache_resource.clear()` rather than patching an already-imported `app` module.
- **Profiling Before Optimizing:** `time.perf_counter()` proved local retrieval (`~4–5ms`) was not the bottleneck; `gemini-3.6-flash` was spending `701` default `thoughts` tokens (`22–30s`), and cold offline SentenceTransformer loads spent `73.25s` in HuggingFace Hub retries. `ThinkingLevel.MINIMAL` and `local_files_only=True` resolved both without changing models or weakening grounding.
