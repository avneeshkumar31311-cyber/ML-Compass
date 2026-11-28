"""Public interface for local semantic embeddings in ML Compass."""

from src.ml_compass.embeddings.exceptions import (
    EmbeddingError,
    InputTooLongError,
    InvalidEmbeddingError,
    ModelLoadError,
)
from src.ml_compass.embeddings.sentence_transformer import SentenceTransformerEmbedder

__all__ = [
    "EmbeddingError",
    "InputTooLongError",
    "InvalidEmbeddingError",
    "ModelLoadError",
    "SentenceTransformerEmbedder",
]
