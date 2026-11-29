# Test Log

Permanent record of automated and manual verification runs for **ML Compass**.

- **Detailed Phase 1.1 Report:** [phase-1-1-pdf-ingestion-test-report.md](test-reports/phase-1-1-pdf-ingestion-test-report.md)

> **Accounting Rule:** The **26 ingestion unit tests** (`13` in `test_pdf_loader.py` + `13` in `test_pdf_validator.py`) are a **subset** of the **39-test** full regression suite (`13` smoke tests + `26` ingestion unit tests = `39` total), not 26 additional tests beyond 39.

---

## Milestone 0.4 — Initial Smoke Tests

### Run 0.4-A: Pre-Test Baseline Discovery *(Reported)*

- **Milestone:** 0.4 — Smoke testing
- **Command Executed:** `pytest`
- **Test Objective:** Confirm baseline test discovery before smoke tests were written.
- **Expected Outcome:** Zero tests collected prior to authoring `tests/test_smoke.py`.
- **Actual Output Summary:** `collected 0 items / no tests ran`.
- **Passed:** 0 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** None reported.
- **Defects Identified:** Missing initial test suite (expected before authoring `tests/test_smoke.py`).
- **Corrections Performed:** Created `tests/test_smoke.py` with 13 smoke test cases.
- **Final Verification Status:** **Baseline Confirmed**

### Run 0.4-B: Initial Smoke Test Suite Execution *(Reported)*

- **Milestone:** 0.4 — Smoke testing
- **Command Executed:** `pytest`
- **Test Objective:** Verify Streamlit foundation rendering (`AppTest`), UI content, configuration files (`.python-version`, `requirements.txt`, `.env.example`), and core dependency imports.
- **Expected Outcome:** All 13 smoke tests pass with no unhandled exceptions.
- **Actual Output Summary:** `13 passed, 0 failed` in `0.48s`.
- **Passed:** 13 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 non-fatal `DeprecationWarning`s from PyMuPDF/SWIG (`SwigPyPacked`, `SwigPyObject`, `swigvarlink` missing `__module__`).
- **Defects Identified:** None.
- **Corrections Performed:** None required.
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 1.1 — PDF Document Ingestion

### Run 1.1-A: Ingestion Unit Test Subset *(Observed in QA Session)*

- **Milestone:** 1.1 — PDF ingestion (Unit subset)
- **Command Executed:** `.venv/bin/python -m pytest -v tests/unit/ingestion/`
- **Test Objective:** Verify PDF path/file validation (`13` tests in `test_pdf_validator.py`) and PyMuPDF page extraction, metadata, blank-page skipping, error handling, and resource cleanup (`13` tests in `test_pdf_loader.py`).
- **Expected Outcome:** All 26 ingestion unit tests pass using `tmp_path` and programmatic PyMuPDF fixtures.
- **Actual Output Summary:** `26 passed, 5 warnings in 0.18s` (subset of the 39-test suite).
- **Passed:** 26 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 non-fatal `DeprecationWarning`s from `<frozen importlib._bootstrap>:488` (`SwigPyPacked`, `SwigPyObject`, `swigvarlink` in PyMuPDF SWIG bindings).
- **Defects Identified:** None across tested public interfaces.
- **Corrections Performed:** None required.
- **Final Verification Status:** **Tested / Passed**

### Run 1.1-B: Full Verbose Regression Suite *(Verified)*

- **Milestone:** 1.1 — PDF ingestion (Complete suite: 13 smoke + 13 PDF loader + 13 PDF validator)
- **Command Executed:** `python -m pytest -v`
- **Test Objective:** Verify Phase 1.1 ingestion code and all existing smoke tests pass together cleanly.
- **Expected Outcome:** 39 passed, 0 failed, 0 skipped.
- **Actual Output Summary:** `39 passed, 5 warnings, 0 failures, 0.58 seconds` *(QA session run `.venv/bin/python -m pytest -v` also recorded `39 passed, 5 warnings in 0.56s`)*.
- **Passed:** 39 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** Same 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s.
- **Defects Identified:** None.
- **Corrections Performed:** None required.
- **Final Verification Status:** **Tested / Passed**

### Run 1.1-C: Full Regression Summary Run *(Verified)*

- **Milestone:** 1.1 — PDF ingestion
- **Command Executed:** `python -m pytest -ra`
- **Test Objective:** Confirm clean regression summary output with `-ra` reporting across all 39 tests.
- **Expected Outcome:** 39 passed, 0 failed, 0 skipped.
- **Actual Output Summary:** `39 passed, 5 warnings, 0 failures, 0.52 seconds`.
- **Passed:** 39 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s.
- **Defects Identified:** None.
- **Corrections Performed:** None required.
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 1.1 (Manual Verification) — PDF Ingestion Smoke Demonstration

- **Milestone:** 1.1 — PDF ingestion (Manual verification)
- **Command Executed:** Inline Python script via `.venv/bin/python` calling `from src.ml_compass.ingestion import extract_pdf_pages` on a temporary two-page PyMuPDF-generated PDF (`ml_compass_smoke_sample.pdf`) in `tempfile.TemporaryDirectory()` (`data/uploads/` was empty during testing).
- **Test Objective:** Confirm end-to-end public API behavior on a two-page text PDF and verify temporary artifact cleanup.
- **Expected Outcome:**
  - `source == "ml_compass_smoke_sample.pdf"` preserved in `PDFIngestionResult` and both `ExtractedPage` objects
  - `total_pages == 2`, `len(pages) == 2`, `skipped_page_numbers == ()`
  - `page_number` 1 and 2 preserved
  - Page 1 and Page 2 text extracted verbatim; temporary directory and PDF removed afterward
- **Actual Output:**
  ```text
  === PDFIngestionResult ===
  source               : ml_compass_smoke_sample.pdf
  total_pages          : 2
  extracted_pages      : 2
  skipped_page_numbers : ()

  --- Page 1 (source=ml_compass_smoke_sample.pdf) ---
  Machine Learning is the study of algorithms that learn from data.

  --- Page 2 (source=ml_compass_smoke_sample.pdf) ---
  Deep Learning uses multi-layer neural networks.

  Cleanup verified (temp file exists): False
  ```
- **Passed:** All manual checks passed | **Failed:** 0 | **Skipped:** 0
- **Warnings:** None emitted during execution.
- **Defects Identified:** None for simple text-based PDFs.
- **Scope Caveat:** Complex PDF layouts, OCR/scanned PDFs, and real-world document variety have **not** been verified; `data/uploads/` was empty during manual testing.
- **Final Verification Status:** **Manually Verified**

---

## Milestone 1.2 — Text Preprocessing & Chunking

### Run 1.2-A: Initial Chunking QA & Defect Discovery *(Observed)*

- **Milestone:** 1.2 — Text preprocessing and chunking (Initial QA)
- **Command Executed:** `.venv/bin/python -m pytest -v tests/unit/chunking/` and `.venv/bin/python -m pytest -v`
- **Actual Output Summary:** `90 passed, 1 failed` (chunking subset); `129 passed, 1 failed` (full suite).
- **Defect Identified:** `test_chunk_pages_no_content_lost_on_zero_overlap` exposed a bug in `_split_text()` (`src/ml_compass/chunking/text_chunker.py`): `_find_split_position(text, end - start)` searched from index `0` of `text` instead of the current window `text[start:end]`, splitting `'Z031'` into `'Z03'` and `'1'`.
- **Correction Performed:** Fixed `_split_text()` to slice `window = text[start:end]` and guard against zero-position leading-delimiter splits. Subsequently, manual inspection also revealed mid-word overlap starts (`end - chunk_overlap`), which were fixed by adding `_align_overlap_start()`.

### Run 1.2-B: Targeted Chunking Suite (Post-Fix & Overlap Regression Tests) *(Verified)*

- **Milestone:** 1.2 — Text preprocessing and chunking (`test_models.py` [22] + `test_text_preprocessor.py` [24] + `test_text_chunker.py` [49])
- **Command Executed:** `.venv/bin/python -m pytest -v tests/unit/chunking/`
- **Test Objective:** Verify `TextChunk` validation/immutability, conservative `normalize_text()`, `chunk_pages()` boundary preferences, metadata/provenance preservation, config validation, and regression tests for window-relative splitting and word-aligned overlap starts.
- **Actual Output Summary:** `95 passed, 5 warnings in 0.13s`
- **Passed:** 95 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`) triggered via package import chain.
- **Final Verification Status:** **Tested / Passed**

### Run 1.2-C: Full Phase 1 Regression Suite *(Verified)*

- **Milestone:** Phase 1 Complete (13 smoke + 26 ingestion + 95 chunking = 134 total)
- **Command Executed:** `.venv/bin/python -m pytest -v`
- **Test Objective:** Verify all Phase 1.1 and Phase 1.2 unit and smoke tests pass together with zero regressions.
- **Actual Output Summary:** `134 passed, 5 warnings in 0.66s`
- **Passed:** 134 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** Same 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s.
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 1.2 (Manual Verification) — PDF-to-Chunks End-to-End Integration

- **Milestone:** Phase 1 End-to-End Integration (`PDF -> extract_pdf_pages() -> chunk_pages()`)
- **Command Executed:** Inline Python script via `.venv/bin/python` creating a temporary two-page ML PDF (`ml_compass_phase1_integration.pdf`) in `tempfile.TemporaryDirectory()`, running `extract_pdf_pages(pdf_path)` followed by `chunk_pages(ingestion_result.pages, chunk_size=180, chunk_overlap=30)`.
- **Actual Output:**
  - `source=ml_compass_phase1_integration.pdf`
  - `total_pages=2, extracted_pages=2`
  - `total_chunks=4 (page1=2, page2=2)`
  - Page 1 chunks (`c1` len `117`, `c2` len `142`); Page 2 chunks (`c1` len `112`, `c2` len `144`)
  - Verified per-page `chunk_index` restart at `1`, `len(c.text) <= 180`, word-aligned overlap starts, page isolation (no cross-page merging), and cleanup (`cleanup_exists=False`).
- **Passed:** All manual integration checks passed | **Failed:** 0 | **Skipped:** 0
- **Final Verification Status:** **Manually Verified**

---

## Milestone 2 — Embeddings and Persistent Vector Store

### Run 2-A: Targeted Embedding Unit Tests *(Verified)*

- **Milestone:** 2 — Embeddings (`tests/unit/embeddings/test_sentence_transformer.py`)
- **Command Executed:** `.venv/bin/python -m pytest -v tests/unit/embeddings/`
- **Test Objective:** Verify lazy loading, model reuse, model injection, `encode_document`/`encode_query` flags, `float32` normalized output, sequence-length detection (`InputTooLongError`), invalid dimension/NaN/Inf rejection, and `ModelLoadError` chaining without downloading Hugging Face weights.
- **Actual Output Summary:** `12 passed, 0 failed` in `0.07s`
- **Passed:** 12 | **Failed:** 0 | **Skipped:** 0 | **Warnings:** 0
- **Final Verification Status:** **Tested / Passed**

### Run 2-B: Targeted Vector Store & Persistence Integration Tests *(Verified)*

- **Milestone:** 2 — Vector Store (`tests/unit/vector_store/test_chroma_store.py`)
- **Command Executed:** `.venv/bin/python -m pytest -v tests/unit/vector_store/`
- **Test Objective:** Verify `ChromaVectorStore` initialization, cosine HNSW space, model/dimension compatibility checks, deterministic IDs, repeatable upserts, similarity search ordering, `where` filtering, `delete_by_source`, `count`, `close`, and persistence across close/reopen using `tmp_path`-backed ChromaDB.
- **Actual Output Summary:** `13 passed, 0 failed` in `1.69s`
- **Passed:** 13 | **Failed:** 0 | **Skipped:** 0 | **Warnings:** 0
- **Final Verification Status:** **Tested / Passed**

### Run 2-C: Full Phase 2 Regression Suite *(Verified)*

- **Milestone:** Phase 2 Complete (`13` smoke + `26` ingestion + `95` chunking + `12` embeddings + `13` vector store = `159` total)
- **Command Executed:** `.venv/bin/python -m pytest -v`
- **Actual Output Summary:** `159 passed, 0 failed, 5 warnings` in `1.30s`
- **Passed:** 159 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 2 (Manual Verification) — Real Model & ChromaDB Persistence Smoke Tests

- **Real Embedding Model Smoke Test:**
  - Loaded `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384` dimensions) via `SentenceTransformerEmbedder`.
  - Verified one-document output shape `(1, 384)` and `get_embedding_dimension()` usage without the deprecated `get_sentence_embedding_dimension()` `FutureWarning` (PyTorch macOS redirect note and HF unauthenticated-request warning may still appear and are non-fatal).
- **Real Embedding + ChromaDB Integration Test:**
  - Embedded `4` chunks with the real model, inserted into ChromaDB, ran similarity search (`3` results returned), closed and reopened the database, and confirmed all `4` stored records remained available and searchable.
  - **Scope Caveat:** This verified integration and persistence only, not formal semantic retrieval-quality evaluation.
- **Final Verification Status:** **Manually Verified**

---

## Milestone 3.1 — Dense Retrieval Service

### Run 3.1-A: Targeted Retrieval Unit & Integration Suite *(Verified)*

- **Milestone:** 3.1 — Dense Retrieval (`tests/unit/retrieval/test_models.py` [24] + `tests/unit/retrieval/test_dense_retriever.py` [15])
- **Command Executed:** `.venv/bin/python -m pytest -v tests/unit/retrieval/`
- **Test Objective:** Verify `DenseRetriever` dependency injection, query/`top_k`/bool/non-int/`source` validation, zero dependency calls on invalid requests, exact query forwarding, single `embed_query()` call, search vector/`top_k`/`where` filter forwarding, empty results, ranking & provenance, error propagation, temporary `tmp_path` ChromaDB integration, and `RetrievedChunk` defensive validation (finite checks, `OverflowError -> ValueError`, boolean rejection, `math.isclose` `1e-9` tolerance, frozen immutability).
- **Actual Output Summary:** `39 passed, 0 failed, 0 warnings` in `0.54s`
- **Passed:** 39 | **Failed:** 0 | **Skipped:** 0 | **Warnings:** 0
- **Final Verification Status:** **Tested / Passed**

### Run 3.1-B: Full Phase 3.1 Regression Suite *(Verified)*

- **Milestone:** Phase 3.1 Complete (`13` smoke + `26` ingestion + `95` chunking + `12` embeddings + `13` vector store + `39` retrieval = `198` total)
- **Command Executed:** `.venv/bin/python -m pytest -v`
- **Actual Output Summary:** `198 passed, 0 failed, 5 warnings` in `1.35s`
- **Passed:** 198 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 non-fatal PyMuPDF/SWIG `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 3.1 (Manual Verification) — Real-Model Dense Retrieval Smoke Test

- **Pipeline:** `SentenceTransformerEmbedder -> DenseRetriever -> ChromaVectorStore` (isolated in a temporary directory, cleaned up after test)
- **Model:** `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384` dimensions)
- **Test Dataset:** 4 synthetic `TextChunk` records across `optimization.pdf`, `deep_learning.pdf`, and `trees.pdf`
- **Query:** `"How does gradient descent update model parameters to minimize loss?"`
- **Observed Top 3 Results:**
  1. Gradient descent explanation — `optimization.pdf`, page `4`; distance `~0.1841`; similarity `~0.8159`
  2. Learning-rate explanation — `optimization.pdf`, page `5`; distance `~0.4154`; similarity `~0.5846`
  3. Backpropagation explanation — `deep_learning.pdf`, page `12`; distance `~0.4743`; similarity `~0.5257`
- **Source Filter Check:** `source="optimization.pdf"` returned `2` matching results; all distances/similarities were finite, ranks sequential (`1, 2, 3`), and provenance preserved.
- **Scope Caveat:** Demonstrates real-model integration and sensible retrieval on a small synthetic example; **not** a formal retrieval-quality evaluation or representative benchmark.
- **Final Verification Status:** **Manually Verified**

---

## Milestone 3.2 — Retrieval Evaluation Framework & Controlled Benchmark

### Run 3.2-A: Evaluation Framework & Benchmark QA Suite *(Verified)*

- **Milestone:** 3.2 — Evaluation (`tests/unit/evaluation/`: `41` in `test_models.py` + `27` in `test_retrieval_metrics.py` + `7` in `test_retrieval_evaluator.py` = `75` framework tests; plus `15` in `test_retrieval_benchmark.py` = `90` evaluation tests)
- **Commands Executed:**
  - `.venv/bin/python -m pytest -v tests/unit/evaluation/test_retrieval_benchmark.py` -> `15 passed, 0 failed, 0 warnings` in `0.43s`
  - `.venv/bin/python -m pytest -q tests/unit/evaluation` -> `90 passed, 0 failed, 0 warnings` in `0.36s`
- **Passed:** 90 | **Failed:** 0 | **Skipped:** 0 | **Warnings:** 0
- **Final Verification Status:** **Tested / Passed**

### Run 3.2-B: Full Phase 3.2 Regression Suite *(Verified)*

- **Milestone:** Phase 3.2 Complete (`13` smoke + `26` ingestion + `95` chunking + `12` embeddings + `13` vector store + `39` retrieval + `90` evaluation = `288` total)
- **Command Executed:** `.venv/bin/python -m pytest -q`
- **Actual Output Summary:** `288 passed, 0 failed, 5 warnings` in `1.40s`
- **Passed:** 288 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 existing non-fatal PyMuPDF/SWIG `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 3.2 (Manual Verification) — Controlled Real-Model Retrieval Benchmark

- **Command Executed:** `python -m scripts.run_retrieval_benchmark` (exit code `0`)
- **Configuration:** `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (`384`-dim) + temporary ChromaDB (`tempfile.TemporaryDirectory()`; existing `storage/chroma/` untouched)
- **Dataset:** `data/evaluation/retrieval_benchmark.json` (`28` synthetic ML chunks, `12` queries covering `12` ML topics)
- **Verified Results:**

| Metric | K=3 | K=5 |
|---|---:|---:|
| Precision | 0.3333 | 0.2000 |
| Recall | 1.0000 | 1.0000 |
| MRR | 1.0000 | 1.0000 |
| Hit Rate | 1.0000 | 1.0000 |

- **Interpretation & Scope Caveat:** All `12` queries retrieved their single labelled relevant chunk at rank `1`. Precision decreases with `K` (`1/3 = 0.3333` -> `1/5 = 0.2000`) because each query has only one labelled relevant chunk. This is a small controlled synthetic development benchmark, **not** representative real-world evidence.
- **Final Verification Status:** **Manually Verified**

---

## Milestone 3.3 — Gemini Grounded Q&A & End-to-End Backend Integration

### Run 3.3-A: Generation Unit Tests (Mocked / Fake Gemini Clients) *(Verified)*

- **Milestone:** 3.3.1 — Gemini Grounded Q&A (`tests/unit/generation/`: `test_models.py`, `test_gemini_generator.py`, `test_rag_service.py`)
- **Command Executed:** `.venv/bin/python -m pytest -q tests/unit/generation`
- **Test Objective:** Verify `SourceCitation`/`GroundedAnswer` invariants, marker-to-`retrieved_chunks` provenance integrity, duplicate/malformed/out-of-range marker rejection, uncited non-abstention rejection, prompt-injection marker isolation, bounded `HttpOptions`/`HttpRetryOptions` retry config, sanitized `LLMGenerationError`, `close()` lifecycle, and `GroundedRAGService` orchestration + abstention without calling Gemini.
- **Actual Output Summary:** `28 passed, 0 failed, 0 warnings` in `0.42s`
- **Passed:** 28 | **Failed:** 0 | **Skipped:** 0 | **Warnings:** 0
- **Final Verification Status:** **Tested / Passed**

### Run 3.3-B: Offline End-to-End RAG Integration Suite *(Verified)*

- **Milestone:** 3.3.2 — End-to-End RAG Integration (`tests/integration/test_rag_pipeline.py`)
- **Command Executed:** `.venv/bin/python -m pytest -q tests/integration`
- **Test Objective:** Verify full `PDF -> extract_pdf_pages -> chunk_pages -> fake embedder -> tmp_path ChromaDB -> DenseRetriever -> GroundedRAGService -> fake Gemini` pipeline plus failure-path resource cleanup (`extract_pdf_pages`, `embed_documents`, `ChromaVectorStore.__init__`/`upsert_chunks`, and Gemini API failure).
- **Actual Output Summary:** `6 passed, 0 failed, 5 warnings` in `1.12s`
- **Passed:** 6 | **Failed:** 0 | **Skipped:** 0 | **Warnings:** 5 existing PyMuPDF/SWIG warnings.
- **Final Verification Status:** **Tested / Passed**

### Run 3.3-C: Full Phase 3 Regression Suite & Dependency Check *(Verified)*

- **Milestone:** Phase 3 Complete (`13` smoke + `26` ingestion + `95` chunking + `12` embeddings + `13` vector store + `39` retrieval + `90` evaluation + `28` generation + `6` integration = `322` total)
- **Commands Executed:**
  - `.venv/bin/python -m pytest -q` -> `322 passed, 0 failed, 5 warnings` in `1.79s`
  - `.venv/bin/python -m py_compile scripts/run_rag_integration_smoke.py` -> exit code `0`
  - `.venv/bin/python -m pip check` -> `No broken requirements found.` (`google-genai==3.6.1`)
- **Passed:** 322 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 existing non-fatal PyMuPDF/SWIG `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 3.3 (Manual Verification) — Live Gemini End-to-End RAG Smoke Test

- **Command Executed:** `python -m scripts.run_rag_integration_smoke` (exit code `0`)
- **Pipeline Exercised:** Synthetic PDF (`ml_compass_rag_smoke.pdf`, `1` page, `1` chunk) -> `extract_pdf_pages()` -> `chunk_pages()` -> real `SentenceTransformerEmbedder` -> temporary ChromaDB (`tempfile.TemporaryDirectory()`) -> `DenseRetriever` -> `GroundedRAGService` -> live Gemini `gemini-3.8-flash` (using configured `.env`).
- **Observed Results:**
  - Grounded answer returned with `[S1]` citation resolved to `ml_compass_rag_smoke.pdf`, page `1`, chunk `1`.
  - Nonexistent `source` filter returned an explicit abstention (`is_abstention=True`, zero citations) without calling Gemini.
  - Temporary ChromaDB and Gemini client resources cleaned up; persistent `storage/chroma/` was not modified.
- **Distinction Note:** Automated unit/integration tests (`28` generation + `6` integration) use fake/mocked Gemini clients and run offline; this manual smoke run verified live Gemini API integration end-to-end.
- **Final Verification Status:** **Manually Verified**

---

## Milestone 4.2 — Streamlit UI, Document Identity, ChromaDB Integration & Latency Optimization

### Run 4.2-A: Full Phase 4 Regression Suite, Dependency & Formatting Checks *(Verified)*

- **Milestone:** Phase 4 Complete (`12` smoke + `26` ingestion + `95` chunking + `13` embeddings + `13` vector store + `46` retrieval + `90` evaluation + `29` generation + `25` app services + `5` Streamlit AppTest + `10` integration [`6` E2E RAG + `4` ChromaDB identity/migration] = `364` total)
- **Commands Executed:**
  - `.venv/bin/python -m pytest -ra` -> `364 passed, 0 failed, 5 warnings` in `2.68s`
  - `.venv/bin/python -m pip check` -> `No broken requirements found.` (exit code `0`)
  - `.venv/bin/python -m py_compile` on changed source & test modules -> exit code `0`
  - `git diff --check` -> exit code `0`
- **Passed:** 364 | **Failed:** 0 | **Skipped:** 0
- **Warnings:** 5 existing non-fatal PyMuPDF/SWIG `DeprecationWarning`s (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`).
- **Final Verification Status:** **Tested / Passed**

---

## Milestone 4 (Manual Verification) — Local Streamlit UI, Multi-Page & Latency Observations

*(Observations recorded from one local test environment running `streamlit run app.py` with `gemini-3.6-flash`; not guaranteed cross-machine benchmarks.)*

- **Manual Functional Checks Passed:**
  - PDF indexing (`25`-page and `50`-page benchmark PDFs indexed in approximately `2–3s` each).
  - Duplicate re-upload detection (identical file skipped without duplicate chunks).
  - Grounded Gemini responses with `[S#]` citations and accurate source/page/chunk provenance.
  - Insufficient-context abstention rendered distinctly without citations.
  - Same-filename document isolation via SHA-256 `document_id` selector labels.
  - **Clear Chat** cleared conversation history without deleting indexed documents.
  - Zero-page invalid PDF safely rejected with a user-facing error without breaking the session.
  - Cross-page answer generation on both `25`-page and `50`-page benchmark PDFs (`~4–5s`).
- **Latency Observations (Local Environment, `gemini-3.6-flash`):**
  - Pre-optimization Q&A latency: approximately `24–31s` (`24–25s` first request, `30–31s` repeat; `time.perf_counter()` diagnosis identified `701` default Gemini `thoughts` tokens taking `22–30s` and `73.25s` offline HuggingFace Hub retries).
  - Post-optimization Q&A latency (`ThinkingLevel.MINIMAL`, `local_files_only=True`, `_legacy_migrated` guard): approximately `5–6s` for a normal question and `4–5s` for cross-page benchmark answers.
- **50-Page Retrieval Observation (Future Improvement):**
  - On the `50`-page benchmark PDF, the generated answer combined information from Pages `4` and `5` and cited Page `38` for preprocessing, whereas Page `6` contained a more direct explanation. Recorded as a future retrieval-precision improvement item.
- **Final Verification Status:** **Manually Verified**
