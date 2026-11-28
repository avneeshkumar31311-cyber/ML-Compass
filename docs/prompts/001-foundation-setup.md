# Prompt 001 — Application Foundation (`Task 4`)

- **Milestone:** 0.3 — Application foundation
- **Prompt ID:** `DEV-003`

```markdown
# TASK 4: Create ML Compass Foundation

Act as a senior Python developer.

The following have already been completed:
- Local Git initialization
- GitHub repository connection
- Python 3.12.7 configured through pyenv
- .venv created and activated
- Initial dependencies installed:
  - streamlit
  - pymupdf
  - python-dotenv
  - pytest
- requirements.txt generated using pip freeze

## Objective

Create the initial application foundation for ML Compass.

Do not implement any RAG functionality yet.

## 1. Create the project structure

ML-Compass/
├── app.py
├── src/
│   ├── __init__.py
│   └── ml_compass/
│       └── __init__.py
├── tests/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ARCHITECTURE_DECISIONS.md
│   └── LEARNING_NOTES.md
├── data/
│   └── uploads/
├── storage/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md

Preserve the existing .git directory, .python-version, README and .gitignore.

Do not overwrite useful existing files.

## 2. Create the initial Streamlit application

Implement app.py with:

- Page title: ML Compass
- Subtitle: AI-powered Machine Learning Knowledge Assistant
- A professional welcome section.
- A brief project description.
- An overview of planned capabilities.
- A knowledge-base status indicating that no documents have been indexed yet.

Use a clean and professional layout.

Do not add document uploading, chat functionality or AI API calls yet.

## 3. Configuration

Create .env.example with:

GEMINI_API_KEY=
GEMINI_MODEL=

Never place real API keys in the repository.

Ensure .env remains excluded by .gitignore.

## 4. Update README.md

Include:
- Project objective.
- Problem statement.
- Planned features.
- Technology stack.
- Project structure.
- Python environment setup instructions.
- Streamlit launch command.

Distinguish planned features from implemented features.

## 5. Documentation templates

Create structured templates for:

- docs/ARCHITECTURE.md
- docs/ARCHITECTURE_DECISIONS.md
- docs/LEARNING_NOTES.md

Do not fabricate implementation details.

## 6. Development constraints

- Use the existing Python virtual environment.
- Do not install additional dependencies.
- Do not modify global Python configuration.
- Do not overwrite Git history.
- Do not modify files outside ML-Compass.
- Keep the implementation simple and modular.
- Do not implement PDF ingestion or RAG yet.

## 7. Completion report

Summarize:
- Files created or modified.
- Application structure.
- Important implementation decisions.
- Command required to launch the application.

This is a DEVELOPMENT-ONLY task.

Do not execute pytest, run smoke tests, or perform separate verification yet. We will conduct testing in the next task.

Stop after implementation and wait for my review.
```
