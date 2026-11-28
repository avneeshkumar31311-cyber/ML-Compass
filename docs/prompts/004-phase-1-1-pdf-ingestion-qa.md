# Prompt 004 — Phase 1.1 PDF Ingestion QA (Automated Unit Tests)

- **Milestone:** 1.1 — PDF ingestion (Automated QA)
- **Prompt ID:** `QA-006`

```markdown
# ML COMPASS — PHASE 1.1 PDF INGESTION QA

Act as a senior Python QA engineer.

The PDF ingestion module has been implemented.

Your task is to create a comprehensive automated test suite for the existing implementation.

This is a TESTING-ONLY task.

IMPORTANT:
- Do not modify production application code.
- Do not rewrite ingestion functions.
- Do not install additional packages.
- Do not modify Git history.
- Do not commit or push.
- If a bug is discovered, report it rather than fixing production code.

## STEP 1: Inspect the implementation

Inspect these files:

src/ml_compass/ingestion/
    __init__.py
    exceptions.py
    models.py
    pdf_validator.py
    pdf_loader.py

Understand:
- The public functions.
- The dataclass definitions.
- The exception hierarchy.
- The validation behaviour.
- The extraction behaviour.

Write tests against the actual implemented public interface, not an assumed interface.

## STEP 2: Create the test structure

Create:

tests/
    unit/
        ingestion/
            __init__.py
            test_pdf_validator.py
            test_pdf_loader.py

Use pytest and its tmp_path fixture.

Generate PDF test fixtures programmatically using the installed PyMuPDF library.

Do not depend on external PDFs or internet access.

Do not commit generated test PDFs.

## STEP 3: Test PDF validation

Cover:

1. Valid PDF path.
2. Path object as input.
3. Missing file.
4. Directory instead of a file.
5. Incorrect file extension.
6. Uppercase PDF extension.
7. Zero-byte file.
8. File with a PDF extension but invalid PDF contents.

Verify that the appropriate custom exceptions are raised.

## STEP 4: Test PDF text extraction

Generate sample PDFs using PyMuPDF.

Test:

1. Single-page PDF extraction.
2. Multi-page PDF extraction.
3. Correct text extraction.
4. Correct source filename.
5. Correct one-indexed page numbers.
6. Correct total page count.
7. Correct PDFIngestionResult structure.
8. Multiple pages with some empty pages.
9. Entirely empty PDF or scanned/image-only PDF.
10. Password-protected PDF, if the installed PyMuPDF API supports creating this fixture.
11. Document resource handling and proper closing.

For blank pages in a partially readable document, verify that their page numbers are recorded in skipped_page_numbers.

For a document with no extractable text, verify that NoExtractableTextError is raised.

For encrypted documents, verify that EncryptedPDFError is raised.

## STEP 5: Test metadata correctness

Verify:

- Source uses the original filename.
- Page numbers start at 1.
- Page numbers correspond to the original PDF.
- ExtractedPage instances contain the expected fields.
- PDFIngestionResult contains the expected total pages and pages.
- Skipped page numbers are correct.

## STEP 6: Test error handling

Verify that:

- Invalid PDFs produce meaningful application-specific exceptions.
- Missing files do not cause unhandled low-level errors.
- Unexpected programming errors are not silently swallowed.
- Error messages explain the problem.
- OCR is not falsely claimed to be supported.

## STEP 7: Test isolation

All tests must:
- Use temporary directories and files.
- Avoid the actual user upload folder.
- Avoid the ChromaDB storage directory.
- Avoid API calls.
- Avoid network access.
- Leave no generated test files in the repository.

Use pytest fixtures where helpful.

## STEP 8: Test coverage quality

Avoid testing implementation details unnecessarily.

Focus on public behaviour, expected outputs, error handling and metadata correctness.

Do not add pytest plugins or other dependencies.

## STEP 9: Execute the tests

Run:

python -m pytest -v tests/unit/ingestion/

Then run the complete existing suite:

python -m pytest -v

Do not modify production code if tests fail.

## FINAL QA REPORT

Report:

1. Test files created.
2. Number of tests collected.
3. Passed tests.
4. Failed tests.
5. Skipped tests and reasons.
6. Any unexpected warnings.
7. Actual pytest output.
8. Production-code defects identified.
9. Recommended corrections.

Distinguish genuinely tested behaviour from untested behaviour.

Stop after testing and reporting. Wait for approval before fixing any production code.
```
