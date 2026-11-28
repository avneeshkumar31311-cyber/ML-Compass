# Prompt 002 — Initial Smoke Tests

- **Milestone:** 0.4 — Smoke testing
- **Prompt ID:** `QA-004`

```markdown
# TASK: Add Initial Smoke Tests for ML Compass

Act as a Python QA engineer.

The initial ML Compass application has been developed, but running pytest currently reports:

collected 0 items
no tests ran

Your task is to add meaningful automated smoke tests.

## Important constraints

- Inspect the existing app.py before writing tests.
- Do not rewrite or redesign the application.
- Do not change existing application functionality.
- Do not install additional packages.
- Use the existing pytest installation.
- Tests must run locally on macOS.
- No external API calls or internet access should be required.

## Tests to implement

Create tests/test_smoke.py.

Include tests for:

1. Application rendering:
   - Use Streamlit AppTest.
   - Load app.py and execute it.
   - Verify that no unhandled application exception occurs.

2. Application content:
   - Verify that the application displays the ML Compass title.
   - Verify that its welcome/description content appears.
   - Verify that the knowledge-base initialization status is displayed.
   - Verify that the planned capabilities section appears.
   - Base assertions on the actual text found in app.py.

3. Project configuration:
   - Verify that .python-version exists.
   - Verify that requirements.txt exists.
   - Verify that .env.example exists.
   - Do not expose or print any secret values.

4. Dependency imports:
   - Verify that streamlit, pymupdf, dotenv and pytest can be imported.

## Test quality

- Give every test a descriptive name.
- Use assertions with useful error messages.
- Avoid unnecessary mocks.
- Do not test features that have not been implemented.
- Keep tests independent of one another.

## Final report

Explain:
- Which test functions were created.
- What each test checks.
- Which application files were inspected or modified.
- How I can execute the tests.

This is a development-only task.

Do not execute pytest yet. I will run the separate testing phase myself.
```
