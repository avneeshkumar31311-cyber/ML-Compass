# Prompt 025 — Phase 4.1: Streamlit UI, Document Identity & Legacy Migration (Dev)

- **Prompt IDs:** `DEV-031`
- **Phase:** 4.1 / 4.1.1 / 4.1.2 (Streamlit UI, SHA-256 Document Identity & Legacy Migration)
- **Summary of Request:**
  - Replace the foundation-only `app.py` with a functional Streamlit multi-PDF upload, persistent Knowledge Base status, **Retrieval Scope** selector, and grounded Q&A chat interface.
  - Add `src/ml_compass/app_services.py` with filename sanitization, SHA-256 `document_id` generation, identical-upload duplicate skip, temporary-file cleanup, per-file error isolation, and `delete_by_document_id()` partial-upsert rollback.
  - Extend `TextChunk` / `chunk_pages()`, `ChromaVectorStore` (`IndexedDocumentInfo`, `list_indexed_documents()`, `has_document()`, `delete_by_document_id()`, idempotent in-place `migrate_legacy_documents()`), `DenseRetriever`, and `GroundedRAGService` for exact `document_id` filtering while preserving legacy records and backward-compatible `source` filtering.
