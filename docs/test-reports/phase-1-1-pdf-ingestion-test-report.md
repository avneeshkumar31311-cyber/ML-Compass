# Phase 1.1 Test Report — PDF Document Ingestion

- **Milestone:** 1.1 — PDF Document Ingestion
- **Status Summary:**
  - **Development:** Completed (`src/ml_compass/ingestion/`)
  - **Automated Ingestion Testing:** 26 tests collected and covered by the full 39-test suite
  - **Full Regression Testing:** Passed (39 passed, 0 failed, 0 skipped)
  - **Manual Two-Page Smoke Test:** Passed
  - **Known Warnings:** Five non-fatal PyMuPDF/SWIG `DeprecationWarning`s

---

## 1. Automated Test Suite Summary

### Test Suite Composition (39 Total Tests)

| Test File | Tests Collected | Scope |
| :--- | :---: | :--- |
| [tests/test_smoke.py](../../tests/test_smoke.py) | 13 | Streamlit `AppTest` rendering, UI content, config files, dependency imports |
| [tests/unit/ingestion/test_pdf_loader.py](../../tests/unit/ingestion/test_pdf_loader.py) | 13 | PyMuPDF extraction, metadata, blank-page skipping, error paths, resource closing |
| [tests/unit/ingestion/test_pdf_validator.py](../../tests/unit/ingestion/test_pdf_validator.py) | 13 | Path/type validation, `~` expansion, `.pdf` suffix check, 0-byte & non-PDF rejection |
| **Total** | **39** | **13 smoke + 26 ingestion unit tests** |

### Execution Results

1. **Full Verbose Regression Run:**
   - **Command:** `python -m pytest -v`
   - **Result:** `39 passed, 5 warnings, 0 failures, 0.58 seconds`
2. **Additional Summary Run:**
   - **Command:** `python -m pytest -ra`
   - **Result:** `39 passed, 5 warnings, 0 failures, 0.52 seconds`
3. **Targeted Ingestion Subset Run (QA Session):**
   - **Command:** `.venv/bin/python -m pytest -v tests/unit/ingestion/`
   - **Result:** `26 passed, 5 warnings in 0.18s`
4. **Full Verbose Run (QA Session):**
   - **Command:** `.venv/bin/python -m pytest -v`
   - **Result:** `39 passed, 5 warnings in 0.56s`

### Non-Fatal Warnings Observed

All runs emitted 5 `DeprecationWarning`s from PyMuPDF's SWIG wrapper types on Python 3.12 (`<frozen importlib._bootstrap>:488` for `SwigPyPacked`, `SwigPyObject`, and `swigvarlink` missing `__module__`). No warnings originated from `ML-Compass` source code.

---

## 2. Manual Two-Page Smoke Test

- **Public Entry Point Tested:** `from src.ml_compass.ingestion import extract_pdf_pages`
- **`data/uploads/` State:** Empty during testing; generated a temporary two-page PDF (`ml_compass_smoke_sample.pdf`) in the system temporary directory via PyMuPDF.
- **Input Content:**
  - Page 1: `Machine Learning is the study of algorithms that learn from data.`
  - Page 2: `Deep Learning uses multi-layer neural networks.`
- **Verified Output:**
  - `source`: `ml_compass_smoke_sample.pdf` (preserved in `PDFIngestionResult` and both `ExtractedPage` records)
  - `total_pages`: `2`
  - `extracted_pages`: `2`
  - `skipped_page_numbers`: `()`
  - `page_number`: `1` and `2` (one-indexed)
  - Extracted text matched expected content verbatim on both pages
  - Temporary directory and PDF removed (`pdf_path.exists() == False`)

---

## 3. Defects & Scope Boundaries

- **Production Defects Found:** None across the tested public interface.
- **Explicitly Unsupported / Unverified Scope:**
  - Scanned / image-only PDFs are **not** supported by OCR (tested to confirm `NoExtractableTextError` is raised).
  - Complex real-world PDF layouts (multi-column academic equations, dense tables, ligatures) have **not** been manually verified.
  - Zero-page PDF handling and unexpected-error cleanup assertions in unit tests used `monkeypatch` around `pymupdf.open` because PyMuPDF forbids saving 0-page PDFs to disk.
