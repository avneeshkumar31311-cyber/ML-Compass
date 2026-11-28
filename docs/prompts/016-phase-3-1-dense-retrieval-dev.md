# Prompt 016 — Phase 3.1 Dense Retrieval Service (Development)

**Prompt ID:** `DEV-018`
**Date:** 2026-11-28
**Category:** Development
**Status:** Completed

## Purpose
Implement `src/ml_compass/retrieval/` (`DenseRetriever`, `RetrievedChunk`, `RetrievalError`, `InvalidRetrievalRequestError`) connecting `SentenceTransformerEmbedder` and `ChromaVectorStore`, and harden `RetrievedChunk.__post_init__()` defensive numerical validation (`math.isclose` `1e-9` tolerance, boolean rejection, `OverflowError -> ValueError`).

## Outcome
Completed — `src/ml_compass/retrieval/` created and verified; Phase 1 & Phase 2 (`cf41153`) untouched.
