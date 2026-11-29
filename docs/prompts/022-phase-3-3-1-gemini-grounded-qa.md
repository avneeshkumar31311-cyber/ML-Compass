# Prompt 022 — Phase 3.3.1 Gemini Grounded Q&A Service (Dev & QA)

**Prompt ID:** `DEV-026` / `QA-027`
**Date:** 2026-11-28 / 2026-11-29
**Category:** Development & QA
**Status:** Completed

## Purpose
Implement `src/ml_compass/generation/` (`GeminiAnswerGenerator`, `GroundedRAGService`, `GroundedAnswer`, `SourceCitation`, `GenerationError` hierarchy) using `google-genai>=3.6.1,<4.0.0` (default `gemini-3.8-flash`), bounded `HttpOptions`/`HttpRetryOptions` retries, citation-to-`retrieved_chunks` provenance validation, and `28` unit tests.

## Outcome
- `tests/unit/generation/`: `28 passed, 0 failed, 0 warnings` (`0.42s`) using fake/mocked Gemini clients.
- `google-genai==3.6.1` installed and `pip check` clean; live Gemini API generation verified with `.env`.
