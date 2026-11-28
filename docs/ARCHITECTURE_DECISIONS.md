# Architecture Decision Records (ADR)

This document tracks key technical and architectural decisions made during the development of ML Compass.

---

## ADR Template

```markdown
## ADR-XXX: [Short Title]

- **Date:** YYYY-MM-DD
- **Status:** Proposed | Accepted | Superseded | Deprecated
- **Context:** What problem or constraint prompted this decision?
- **Decision:** What approach was chosen?
- **Consequences:** What trade-offs, benefits, or follow-up work result from this decision?
```

---

## ADR-001: Foundational Project Structure and Streamlit Shell

- **Date:** 2026-11-28
- **Status:** Accepted
- **Context:** Before implementing PDF ingestion, vector storage, or LLM integrations, the project needs a clean, modular repository layout, environment configuration template, and minimal Streamlit entry point.
- **Decision:** Separate the Streamlit entry point (`app.py`) from the core Python package (`src/ml_compass/`), reserve `data/uploads/` and `storage/` for future artifacts, define `.env.example` without secrets, and keep RAG components unimplemented until subsequent tasks.
- **Consequences:** Establishes clear boundaries between UI and future domain logic while keeping the initial milestone lightweight and easy to test.
