# Learning Notes

A structured log for technical insights, experiments, pitfalls, and takeaways encountered while building ML Compass.

---

## Note Template

```markdown
## [Topic / Milestone]

- **Date:** YYYY-MM-DD
- **Area:** Ingestion | Chunking | Embeddings | Retrieval | Generation | Evaluation | Tooling
- **Summary:** Brief description of what was explored or learned.
- **Key Takeaways:**
  - Point 1
  - Point 2
- **Open Questions:**
  - Question 1
```

---

## Foundation Setup Notes

- **Date:** 2026-11-28
- **Area:** Tooling
- **Summary:** Initialized the ML Compass project structure, Streamlit foundation shell, `.env.example` configuration template, and documentation scaffolding.
- **Key Takeaways:**
  - Separating `app.py` from `src/ml_compass/` sets up clean boundaries before ingestion and RAG logic are added.
  - Keeping `.env` excluded in `.gitignore` while tracking `.env.example` ensures required configuration keys are documented without risking leaked credentials.
- **Open Questions:**
  - Which chunking strategy and embedding configuration will best fit technical ML PDFs in upcoming milestones?
