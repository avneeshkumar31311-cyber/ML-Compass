# Prompt 003 — Phase 1.1 PDF Document Ingestion (Development)

- **Milestone:** 1.1 — PDF ingestion (Development)
- **Prompt ID:** `DEV-005`

```markdown
# PHASE 1.1 — Implement PDF Document Ingestion

Act as a senior Python engineer specializing in document processing and RAG systems.

We are developing ML Compass, a modular Retrieval-Augmented Generation application.

The project foundation has already been completed.

Environment:
- macOS
- Python 3.12.7
- Existing virtual environment: .venv
- PyMuPDF already installed
- pytest already installed
- Project uses src/ml_compass as its main Python package

Your task is to implement the first functional module: PDF Document Ingestion.

IMPORTANT: This is a DEVELOPMENT-ONLY task. Do not execute tests, run pytest, make Git commits or push to GitHub. Testing will be a separate task after implementation.

# 1. Module architecture

Create:

src/ml_compass/ingestion/
    __init__.py
    exceptions.py
    models.py
    pdf_validator.py
    pdf_loader.py

Keep all ingestion-related responsibilities inside this package.

Do not modify the existing project structure unnecessarily.

# 2. Define structured data models

In models.py, create typed dataclasses.

A. ExtractedPage

Fields:
- text: str
- source: str
- page_number: int

B. PDFIngestionResult

Fields:
- source: str
- total_pages: int
- pages: tuple of ExtractedPage
- skipped_page_numbers: tuple of integers

Use appropriate immutable dataclasses where reasonable.

Page numbers must be one-indexed, matching how humans see PDF pages.

Store only the original filename in source metadata, not the absolute local filesystem path.

# 3. Define custom exceptions

In exceptions.py, create a small, meaningful exception hierarchy.

Include:
- PDFIngestionError
- InvalidPDFError
- EncryptedPDFError
- NoExtractableTextError

Use clear error messages that will eventually be suitable for display in the Streamlit application.

Do not expose unnecessary internal stack traces to users.

# 4. PDF validation

Implement pdf_validator.py.

Create a function:

validate_pdf_file(file_path)

It should:

1. Accept a string or pathlib.Path.
2. Expand user directory notation if necessary.
3. Check that the file exists.
4. Check that it is a regular file.
5. Check that the extension is .pdf, case-insensitively.
6. Reject zero-byte files.
7. Return the validated Path.

Do not assume that a .pdf extension guarantees a valid PDF. Actual PDF integrity must be checked by the loader using PyMuPDF.

# 5. PDF extraction

Implement pdf_loader.py using the installed PyMuPDF package.

Create a public function:

extract_pdf_pages(file_path) -> PDFIngestionResult

Implementation requirements:

1. Call the PDF validation function first.
2. Open the document using PyMuPDF.
3. Handle invalid or corrupted PDFs using InvalidPDFError.
4. Detect password-protected PDFs and raise EncryptedPDFError.
5. Handle PDFs with no pages appropriately.
6. Extract text page by page.
7. Use a reading-order-aware text extraction option where appropriate.
8. Strip unnecessary leading and trailing whitespace without destroying meaningful internal line breaks.
9. Preserve the original filename.
10. Preserve original one-indexed page numbers.
11. Skip pages with no extractable text and record their page numbers in skipped_page_numbers.
12. If the entire PDF contains no extractable text, raise NoExtractableTextError.

Include a clear message explaining that the file may be scanned and that OCR is not currently supported.

Make sure PyMuPDF documents are closed correctly, including when an exception occurs.

Do not silently suppress unexpected errors.

# 6. Public package interface

In ingestion/__init__.py, expose the appropriate public functions, dataclasses and exceptions.

Keep the interface simple.

A future module should be able to import the ingestion functionality without importing Streamlit or the LLM provider.

# 7. Code quality

- Use Python type hints.
- Use clear function and class names.
- Add docstrings to public functions.
- Avoid unnecessary abstractions.
- Keep extraction separate from Streamlit.
- Keep validation separate from extraction.
- Do not add dependencies.
- Do not perform OCR.
- Do not save embeddings or vectors.
- Do not implement chunking yet.
- Do not integrate the PDF uploader yet.

# 8. Documentation updates

Update:

docs/ARCHITECTURE.md

Document the PDF ingestion module and its input/output flow.

Update:

docs/LEARNING_NOTES.md

Explain:
- PDF parsing.
- Text extraction.
- Metadata.
- One-indexed page numbering.
- Why scanned PDFs require OCR.
- Why ingestion and chunking are separate responsibilities.

Update:

docs/ARCHITECTURE_DECISIONS.md

Record why PyMuPDF was selected for initial PDF extraction and mention alternatives such as PyMuPDF4LLM, pdfplumber and Unstructured.

Update README.md to accurately indicate that PDF ingestion implementation has started or been completed according to the actual code state. Do not claim testing has passed.

# 9. Completion report

After development, report:

1. Files created and modified.
2. Responsibilities of each module.
3. Public functions and their input/output types.
4. How errors are handled.
5. How another module will use this ingestion functionality.
6. Any known limitations.

Do not execute pytest or other test suites.

Do not commit or push to Git.

Stop after implementation and wait for my separate testing instructions.
```
