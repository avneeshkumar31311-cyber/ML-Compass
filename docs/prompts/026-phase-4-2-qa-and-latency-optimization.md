# Prompt 026 — Phase 4.2: Comprehensive QA & Latency Optimization

- **Prompt IDs:** `QA-032`, `OPT-033`
- **Phase:** 4.2 (QA + Latency Diagnosis & Optimization)
- **Summary of Request:**
  - Write unit, real ChromaDB integration, retrieval/RAG filtering, and Streamlit `AppTest` suites (`tests/unit/test_app_services.py`, `tests/integration/test_vector_store_identity.py`, `tests/unit/retrieval/test_document_filtering.py`, `tests/unit/test_streamlit_app.py`, and updated `tests/test_smoke.py`).
  - Fix backward-compatibility defect in `GroundedRAGService.answer_question()` when `document_id is None`.
  - Profile Q&A latency with `time.perf_counter()` and implement minimal optimizations: `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)` in `GeminiAnswerGenerator._build_config()`, local-first `local_files_only=True` loading in `SentenceTransformerEmbedder._get_model()`, and `_legacy_migrated` scan skipping in `ChromaVectorStore`.
  - Verify full regression suite (`364 passed, 0 failed, 5 warnings`), `pip check`, `py_compile`, and `git diff --check`.
