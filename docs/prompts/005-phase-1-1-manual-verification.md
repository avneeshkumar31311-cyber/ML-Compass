# Prompt 005 — Phase 1.1 Manual Verification (PDF Ingestion)

- **Milestone:** 1.1 — PDF ingestion (Manual verification)
- **Prompt ID:** `MAN-007`

```markdown
# MANUAL VERIFICATION — PDF INGESTION

Perform a manual smoke test of the implemented PDF ingestion module.

This is a testing-only task.

1. Inspect the existing ingestion tests and identify the correct public import path for extract_pdf_pages().
2. Check whether data/uploads contains a text-based PDF.
3. If one exists, use it for the demonstration.
4. If none exists, generate a temporary two-page PDF using PyMuPDF in the system temporary directory.

The temporary PDF must contain:

Page 1:
Machine Learning is the study of algorithms that learn from data.

Page 2:
Deep Learning uses multi-layer neural networks.

5. Call the actual public extract_pdf_pages() function from the implemented ingestion module.
6. Verify:
   - Total pages equals 2.
   - Two pages were extracted.
   - First page has page_number 1.
   - Second page has page_number 2.
   - Correct source filename is preserved.
   - Extracted text matches the expected content.
   - No pages were skipped.

7. Print the actual returned data in a readable format.
8. Clean up temporary files.

Constraints:
- Do not modify production code.
- Do not modify existing tests.
- Do not install dependencies.
- Do not commit or push.
- Report failures honestly.

Provide the actual demonstration output and stop.
```
