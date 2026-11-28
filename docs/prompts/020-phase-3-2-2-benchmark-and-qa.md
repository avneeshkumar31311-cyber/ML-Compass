# Prompt 020 — Phase 3.2.2 Controlled Benchmark, QA & Execution

**Prompt ID:** `DEV-023` / `QA-024`
**Date:** 2026-11-28
**Category:** Development, QA & Verification
**Status:** Completed

## Purpose
Create `data/evaluation/retrieval_benchmark.json` (`28` synthetic ML chunks, `12` queries) and `scripts/run_retrieval_benchmark.py` (`K=3` and `K=5` in temporary ChromaDB), add `15` benchmark QA tests (`test_retrieval_benchmark.py`), fix loader validation/duplicate/CLI path issues, and run the real benchmark (`python -m scripts.run_retrieval_benchmark`).

## Outcome
- Automated tests: `90/90` evaluation tests, `288/288` full regression suite (`5` non-fatal PyMuPDF/SWIG warnings).
- Real benchmark (exit code `0`, temporary ChromaDB): `K=3` (`Precision=0.3333`, `Recall=1.0000`, `MRR=1.0000`, `Hit Rate=1.0000`), `K=5` (`Precision=0.2000`, `Recall=1.0000`, `MRR=1.0000`, `Hit Rate=1.0000`).
