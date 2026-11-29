"""Structured data models for vector similarity search results."""

from dataclasses import dataclass

from src.ml_compass.chunking.models import TextChunk


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """Single similarity search hit reconstructed from the vector store.

    Attributes:
        id:       Deterministic record identifier in the vector store.
        chunk:    Reconstructed ``TextChunk`` with full source/page provenance.
        distance: Similarity distance returned by Chroma (lower is closer).
    """

    id: str
    chunk: TextChunk
    distance: float


@dataclass(frozen=True, slots=True)
class IndexedDocumentInfo:
    """Summary of an indexed document version (or legacy source) in ChromaDB."""

    source: str
    document_id: str | None
    chunk_count: int
    is_legacy: bool = False
    page_count: int | None = None
