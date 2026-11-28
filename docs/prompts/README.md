# Prompt Archive (`docs/prompts/`)

This directory stores verbatim copies of available development, QA, manual verification, and documentation prompts used while building **ML Compass**.

> **Note:** Earlier setup prompts (`HIST-000` Git initialization, `HIST-001` GitHub connection, `HIST-002` Python environment) were executed before prompt archiving began and their exact wording is unavailable, so they are summarized in [PROMPT_LOG.md](../PROMPT_LOG.md) without fabricated prompt text.

## Archived Prompts

- [001-foundation-setup.md](001-foundation-setup.md) — Milestone 0.3 (`DEV-003`): Application foundation
- [002-initial-smoke-tests.md](002-initial-smoke-tests.md) — Milestone 0.4 (`QA-004`): Initial smoke tests
- [003-phase-1-1-pdf-ingestion-dev.md](003-phase-1-1-pdf-ingestion-dev.md) — Milestone 1.1 (`DEV-005`): PDF ingestion development
- [004-phase-1-1-pdf-ingestion-qa.md](004-phase-1-1-pdf-ingestion-qa.md) — Milestone 1.1 (`QA-006`): PDF ingestion QA unit tests
- [005-phase-1-1-manual-verification.md](005-phase-1-1-manual-verification.md) — Milestone 1.1 (`MAN-007`): Manual PDF ingestion smoke test
- [006-documentation-memo-init.md](006-documentation-memo-init.md) — Documentation initialization (`DOC-008`)
- [007-phase-1-1-documentation-update.md](007-phase-1-1-documentation-update.md) — Phase 1.1 documentation sync (`DOC-009`)

## Archiving Rules for Future Prompts

1. **Before implementation or testing begins**, save the complete, unmodified prompt text as `docs/prompts/<NNN>-<phase-or-task-slug>.md`.
2. Do not edit historical prompt files after a milestone finishes; record outcomes and links in [PROMPT_LOG.md](../PROMPT_LOG.md).
3. Link corresponding test outputs in [docs/test-reports/](../test-reports/) and [TEST_LOG.md](../TEST_LOG.md).
4. **Never** store real API keys, secrets, or sensitive local file contents inside archived prompts.
