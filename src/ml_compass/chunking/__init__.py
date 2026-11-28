"""Public interface for text preprocessing and chunking in ML Compass.

Accepts ``ExtractedPage`` objects from the ingestion pipeline and produces
retrieval-sized ``TextChunk`` objects with preserved source and page provenance.

Typical usage::

    from src.ml_compass.ingestion import extract_pdf_pages
    from src.ml_compass.chunking import chunk_pages

    result = extract_pdf_pages("data/uploads/example.pdf")
    chunks = chunk_pages(result.pages)

    for chunk in chunks:
        print(chunk.source, chunk.page_number, chunk.chunk_index)
        print(chunk.text)
"""

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.chunking.text_chunker import chunk_pages
from src.ml_compass.chunking.text_preprocessor import normalize_text

__all__ = [
    "TextChunk",
    "chunk_pages",
    "normalize_text",
]
