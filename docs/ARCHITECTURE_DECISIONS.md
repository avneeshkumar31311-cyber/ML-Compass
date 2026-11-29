# Architecture Decision Records (ADR)

This document tracks key technical and architectural decisions made during the development of **ML Compass**, including alternatives considered and known limitations.

---

## ADR Template

```markdown
## ADR-XXX: [Short Title]

- **Date:** YYYY-MM-DD
- **Status:** Proposed | Accepted | Superseded | Deprecated
- **Context:** What problem or constraint prompted this decision?
- **Decision:** What approach was chosen?
- **Alternatives Considered:** What other options were evaluated?
- **Limitations:** What constraints or known gaps remain?
- **Consequences:** What trade-offs, benefits, or follow-up work result from this decision?
```

---

## ADR-001: Git Hygiene and Modular Project Architecture

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** ML Compass will grow from a minimal Streamlit UI into a multi-stage RAG pipeline (ingestion, chunking, embeddings, vector storage, LLM generation, evaluation). Coupling logic directly inside `app.py` or committing local artifacts/secrets would make testing brittle and risk credential leaks.
- **Decision:**
  - Separate the Streamlit entry point (`app.py`) from the core Python package (`src/ml_compass/`), and keep `src/ml_compass/ingestion/` free of Streamlit or LLM imports.
  - Organize tests in `tests/` (`tests/test_smoke.py` and `tests/unit/ingestion/`), documentation in `docs/`, and local runtime folders in `data/uploads/` and `storage/`.
  - Enforce `.gitignore` exclusions for `.env`, `.env.*` (with `!.env.example`), `.venv/`, `data/uploads/`, and `storage/chroma/`.
- **Alternatives Considered:**
  - **Single-script Streamlit app:** Faster for a tiny demo, but prevents clean unit testing and couples UI reruns to domain logic.
  - **Flat root-level modules:** Harder to scale cleanly once chunking, retrieval, and evaluation packages are added.
- **Limitations:** Running `streamlit run app.py` or `pytest` currently relies on executing from the repository root (unless an editable package config like `pyproject.toml` is added later).
- **Consequences:** Enables fast, headless unit testing of domain modules and clean incremental growth across RAG phases.

---

## ADR-002: Python 3.12.7 with `pyenv` and Project-Local `.venv`

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** macOS ships a system Python that should not be modified globally, and ML/PDF libraries require consistent Python versions and reproducible dependencies across development and testing.
- **Decision:** Pin Python `3.12.7` via `pyenv` (`.python-version`), create a project-local virtual environment (`.venv/`), and lock installed package versions in `requirements.txt` (`streamlit==1.67.0`, `pymupdf==2.2`, `python-dotenv==1.2.4`, `pytest==9.2.0`).
- **Alternatives Considered:**
  - **Global Python / Homebrew `pip install`:** Risks dependency conflicts across projects.
  - **Conda / Poetry / uv:** Capable tools, but standard `pyenv` + `venv` + `requirements.txt` keeps onboarding simple with zero extra toolchain overhead.
- **Limitations:** `requirements.txt` created via `pip freeze` pins transitive packages alongside direct dependencies, so future upgrades require regenerating carefully inside `.venv`.
- **Consequences:** Reproducible local runtime on macOS and clean isolation from system packages.

---

## ADR-003: Select PyMuPDF for Initial PDF Extraction

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Phase 1.1 requires fast, local, page-level text extraction from PDFs without adding new dependencies, while preserving one-indexed page numbers, filename metadata, and explicit detection of encrypted, corrupted, or textless PDFs.
- **Decision:** Use `pymupdf` (`2.2`) inside `src/ml_compass/ingestion/pdf_loader.py` with `filetype="pdf"`, `document.needs_pass`, `document.is_pdf`, and reading-order sorting (`page.get_text("text", sort=True)`), wrapped in a `try...finally: document.close()` block.
- **Alternatives Considered:**
  - **PyMuPDF4LLM:** Produces LLM-friendly Markdown, but introduces formatting assumptions before chunking strategy is designed.
  - **pdfplumber:** Strong for structured table extraction, but slower on large documents and not in the initial minimal dependency set.
  - **Unstructured:** Supports many file types, but brings heavy external dependencies beyond Phase 1.1 scope.
- **Limitations:**
  - Does not perform OCR on scanned/image-only PDFs (`NoExtractableTextError` is raised).
  - Plain text mode (`"text", sort=True`) has not yet been manually validated on complex academic layouts, equations, or multi-column tables (verified via 26 automated ingestion unit tests and a two-page plain-text manual smoke test).
  - Emits 5 non-fatal upstream SWIG `DeprecationWarning`s on Python 3.12 import (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Consequences:** Fast, zero-network ingestion isolated behind a clean interface so another parser can replace PyMuPDF internals later without breaking callers.

---

## ADR-004: Immutable Dataclasses (`frozen=True, slots=True`) for Ingestion Models

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Ingestion outputs (`ExtractedPage` and `PDFIngestionResult`) cross module boundaries into future chunking, indexing, and citation pipelines. Mutable dictionaries or lists risk accidental mutation and schema drift.
- **Decision:** Model ingestion data using `@dataclass(frozen=True, slots=True)` with `tuple` collections (`pages`, `skipped_page_numbers`), filename-only `source`, and `__post_init__` checks in `ExtractedPage` (`page_number >= 1` and non-empty `source`).
- **Alternatives Considered:**
  - **Plain Python `dict`s:** Flexible, but lack static type safety, IDE autocomplete, and immutability guarantees.
  - **Pydantic models:** Rich runtime validation, but adds an extra dependency/abstraction layer unnecessary for internal typed DTOs.
- **Limitations:** JSON serialization requires explicit conversion (e.g., `dataclasses.asdict`) if ingestion results are ever persisted or sent over HTTP.
- **Consequences:** Strong type hints, low memory overhead, guaranteed one-indexed provenance, and immutable data flow into future pipeline stages.

---

## ADR-005: Custom Domain Exception Hierarchy for PDF Ingestion

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Future Streamlit UI and batch ingestion callers need clear, non-technical error messages for user-recoverable file issues (missing file, wrong format, password lock, scanned PDF) without swallowing unexpected Python bugs.
- **Decision:** Define `PDFIngestionError` as the base exception with specific subclasses (`InvalidPDFError`, `EncryptedPDFError`, `NoExtractableTextError`) in `src/ml_compass/ingestion/exceptions.py`. Catch only filesystem validation conditions and PyMuPDF format exceptions (`EmptyFileError`, `FileDataError`), letting unexpected exceptions propagate.
- **Alternatives Considered:**
  - **Returning error codes / `(result, error)` tuples:** Forces every caller to check status flags manually and weakens Pythonic `try/except` control flow.
  - **Catching bare `Exception`:** Risks masking real programming errors (`TypeError`, `AttributeError`) as invalid PDF messages.
- **Limitations:** OS-level `PermissionError` when opening an unreadable `.pdf` is not currently mapped to `InvalidPDFError` and will propagate directly.
- **Consequences:** Callers can catch `PDFIngestionError` for clean UI alerts or handle individual failure cases specifically, while internal bugs remain visible during QA.

---

## ADR-006: Page-Aware Character-Based Chunking with Word-Aligned Overlap

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Phase 1.2 needs a deterministic, zero-dependency way to transform `ExtractedPage` objects into retrieval-sized chunks for Phase 2 embeddings, while preserving exact `(source, page_number)` provenance and avoiding mid-word overlap artifacts.
- **Decision:**
  - Implement character-based chunking in `src/ml_compass/chunking/` using Python's standard library only, with defaults `chunk_size=1500` and `chunk_overlap=200`.
  - Process every `ExtractedPage` independently (never merging text across pages) and reset `chunk_index` to `1` per page on immutable `TextChunk` records (`@dataclass(frozen=True, slots=True)`).
  - Prefer natural split boundaries in order: paragraph (`\n\n`) → line (`\n`) → sentence (`". "`, `"! "`, `"? "`) → whitespace (`" "`) → hard character cut, searching strictly within `window = text[start:end]`.
  - Align `chunk_overlap > 0` starting positions via `_align_overlap_start()` to step backwards to a complete word boundary when possible, while strictly enforcing `len(chunk.text) <= chunk_size` and forward progress.
- **Alternatives Considered:**
  - **Token-based chunking (`tiktoken` / HuggingFace tokenizers):** Coupled to a specific model's vocabulary and adds external dependencies before the Phase 2 embedding model is chosen.
  - **Blind character-offset overlap (`end - chunk_overlap`):** Simpler, but frequently starts subsequent chunks mid-word (e.g., `odel` instead of `model`), harming readability and retrieval snippets.
  - **Cross-page document concatenation:** Produces more uniform chunk sizes near page breaks, but blurs page-level citation provenance.
- **Limitations:**
  - Character length (`1500`) is an approximation of token count (~300–400 tokens) and will be evaluated/tuned once the embedding model is selected in Phase 2.
  - Sentence boundary detection uses simple punctuation + space heuristics (`". "`, `"! "`, `"? "`), so abbreviations like `Fig. 2` can act as sentence boundaries.
  - Token-based chunking is intentionally deferred until embedding-model selection and retrieval evaluation.
- **Consequences:** Clean, deterministic, stdlib-only chunking with unambiguous `(source, page_number, chunk_index)` provenance and readable word-aligned overlaps ready for Phase 2 indexing.

---

## ADR-007: Local Baseline Embeddings (`multi-qa-MiniLM-L6-cos-v1`) and External-Vector ChromaDB Persistence

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Phase 2 requires local semantic embedding generation and persistent vector storage without coupling to external embedding APIs, while preserving full `TextChunk` provenance and preventing incompatible vectors from mixing in the same collection.
- **Decision:**
  - Use `sentence-transformers==6.3.0` with `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384`-dim, normalized `float32`, `512` max word-piece tokens, `cpu` default) wrapped in a lazy-loading `SentenceTransformerEmbedder` supporting model injection for offline unit tests and `get_embedding_dimension()`.
  - Use `chromadb==1.5.9` (`PersistentClient` at `storage/chroma/`, collection `ml_compass_chunks`, `"hnsw:space": "cosine"`) with `embedding_function=None` so all vectors are supplied externally by `SentenceTransformerEmbedder`.
  - Store `embedding_model_name` and `embedding_dimension` in collection metadata and validate compatibility on reopen (`CollectionCompatibilityError`).
  - Use deterministic chunk IDs (`{source}::p{page_number}::c{chunk_index}`) and keep `storage/chroma/` excluded from Git via `.gitignore`.
- **Alternatives Considered:**
  - **Chroma's built-in default embedding function:** Couples storage to Chroma's internal ONNX model and hides model configuration/token validation.
  - **FAISS / in-memory index:** Lacks built-in metadata filtering and persistent collection management out of the box.
  - **Committing `storage/chroma/` to Git:** Bloats repository history with binary SQLite/HNSW index files derived from local documents.
- **Limitations:**
  - `multi-qa-MiniLM-L6-cos-v1` is a general semantic baseline; retrieval quality on ML-specific documents is not yet evaluated.
  - Inputs exceeding `512` tokens raise `InputTooLongError` rather than silently truncating.
- **Consequences:** Fast imports, offline unit testability, repeatable idempotent upserts, and safe local persistence ready for Phase 3 retrieval and evaluation.

---

## ADR-008: Modular Dense Retrieval Service with Dependency Injection and Defensive Result Validation

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Phase 3.1 needs a clean retrieval service connecting `SentenceTransformerEmbedder` and `ChromaVectorStore` without duplicating embedding or database logic, while protecting downstream RAG generation from malformed or numerically inconsistent retrieval results.
- **Decision:**
  - Implement `DenseRetriever` in `src/ml_compass/retrieval/dense_retriever.py` accepting injected `SentenceTransformerEmbedder` and `ChromaVectorStore` instances.
  - Reuse `embed_query()` (once per query) and `ChromaVectorStore.search()` (forwarding `top_k` and optional `where={"source": source}`), returning an immutable `tuple[RetrievedChunk, ...]`.
  - Model hits with `@dataclass(frozen=True, slots=True)` `RetrievedChunk(id, chunk, rank, distance, similarity_score)` where `similarity_score = 1.0 - distance` (a derived cosine similarity, not a probability) and `__post_init__` validates finite real numbers (`OverflowError` -> `ValueError`), rejects booleans, and enforces consistency via `math.isclose(..., rel_tol=1e-9, abs_tol=1e-9)`.
  - Keep retrieval-quality evaluation separate in Phase 3.2 rather than coupling evaluation harnesses or arbitrary similarity thresholds into `DenseRetriever`.
- **Alternatives Considered:**
  - **Constructing embedder/store inside `DenseRetriever`:** Couples retrieval to filesystem paths and model weights, making unit tests slower and harder to isolate.
  - **Filtering by a hardcoded similarity threshold:** Risky before retrieval-quality evaluation establishes empirical score distributions on ML documents.
- **Limitations:**
  - Dense semantic retrieval only (lexical/hybrid retrieval and reranking remain future enhancements).
  - Exact `source` filtering requires matching the stored filename.
- **Consequences:** Easy offline unit testing via spy/fake injection, strict numerical safety on retrieval outputs, and clean separation for Phase 3.2 evaluation and Phase 3.3 Gemini Q&A.

---

## ADR-012: SHA-256 Document Identity, Idempotent Legacy Migration, and Targeted Rollback

- **Date:** 2026-11-29
- **Status:** Accepted (Phase 4.1.1 / 4.1.2)
- **Decision:** Identify uploaded PDFs with `compute_document_id(sanitized_filename, content)` (`SHA-256` over `filename + \x00 + bytes`), store `document_id` in `TextChunk` and ChromaDB metadata/chunk IDs (`{document_id}::p{page}::c{chunk}`), skip identical re-uploads (`has_document()`), roll back only the new `document_id` on partial upsert failure (`delete_by_document_id()`), and migrate legacy records lacking `document_id` in-place via `collection.update()` with `legacy:<sha256(source)>` and `is_legacy=True`.
- **Rationale:** Filename-only chunk IDs and `delete_by_source()` overwrite distinct versions sharing a filename and risk deleting existing data on failure; in-place `collection.update()` preserves legacy chunk IDs, text, and embeddings without re-embedding while enabling exact `document_id` filtering.
- **Consequences:** Identical re-uploads are idempotent, same-name versions coexist cleanly, and legacy records filter independently from modern uploads.

---

## ADR-013: Minimal Gemini Thinking Budget and Local-First Embedding Loading

- **Date:** 2026-11-29
- **Status:** Accepted (Phase 4 Latency Optimization)
- **Decision:** Configure `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)` in `GeminiAnswerGenerator._build_config()`, attempt `SentenceTransformer(..., local_files_only=True)` before falling back to network loading, and skip repeated `migrate_legacy_documents()` scans via `_legacy_migrated`.
- **Rationale:** `time.perf_counter()` profiling showed `gemini-3.6-flash` spending `701` internal `thoughts` tokens (`22–30s`) by default for grounded Q&A, and offline cold loads spending `73.25s` in HuggingFace Hub retries.
- **Consequences:** Preserves grounding, `[S#]` citations, and abstention while reducing local Q&A latency from `~24–31s` to `~5–6s` and cold local model loads to `~0.15s–3.3s` without changing models or `.env`.
