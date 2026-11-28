# Prompt 010 — Phase 1.2 Code Review and Automated QA

**Prompt ID:** `QA-012`
**Date:** 2026-11-28
**Category:** QA / Code Review
**Status:** Completed

## Purpose
Inspect `src/ml_compass/chunking/`, report code review findings, and build `tests/unit/chunking/` (`__init__.py`, `test_models.py`, `test_text_preprocessor.py`, `test_text_chunker.py`).

## Outcome
- Created 91 unit tests (`22` models + `24` preprocessor + `45` chunker).
- Targeted run: `90 passed, 1 failed`; full run: `129 passed, 1 failed`.
- `test_chunk_pages_no_content_lost_on_zero_overlap` exposed a genuine window-offset bug in `_split_text()` (`_find_split_position(text, end - start)`).
