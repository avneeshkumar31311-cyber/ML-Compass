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
