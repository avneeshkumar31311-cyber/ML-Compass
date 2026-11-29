# Prompt 023 — Phase 3.3.2 End-to-End RAG Integration (Dev, QA & Live Smoke)

**Prompt ID:** `DEV-028` / `QA-029`
**Date:** 2026-11-29
**Category:** Development, QA & Live Verification
**Status:** Completed

## Purpose
Create `scripts/run_rag_integration_smoke.py` and `tests/integration/test_rag_pipeline.py`, wrap the smoke workflow in an outer `try/finally` for failure-path resource cleanup, and verify both offline integration tests and the live end-to-end Gemini smoke test.

## Outcome
- `tests/integration/`: `6 passed, 0 failed, 5 warnings` (`1.12s`).
- Full regression suite: `322 passed, 0 failed, 5 warnings` (`1.79s`).
- Live smoke test (`python -m scripts.run_rag_integration_smoke`): exited `0`, `[S1]` resolved to `ml_compass_rag_smoke.pdf` page `1` chunk `1`, nonexistent source filter abstained with 0 citations, `storage/chroma/` untouched.
