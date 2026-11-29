"""Public interface for persistent vector storage in ML Compass."""

from src.ml_compass.vector_store.chroma_store import ChromaVectorStore
from src.ml_compass.vector_store.exceptions import (
    CollectionCompatibilityError,
    InvalidVectorError,
    VectorStoreError,
)
from src.ml_compass.vector_store.models import (
    IndexedDocumentInfo,
    VectorSearchResult,
)

__all__ = [
    "ChromaVectorStore",
    "CollectionCompatibilityError",
    "IndexedDocumentInfo",
    "InvalidVectorError",
    "VectorSearchResult",
    "VectorStoreError",
]
