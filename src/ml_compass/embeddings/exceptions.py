"""Custom exception hierarchy for embedding generation in ML Compass."""


class EmbeddingError(Exception):
    """Base exception for errors encountered during embedding generation."""


class ModelLoadError(EmbeddingError):
    """Raised when the embedding model fails to load or initialize."""


class InputTooLongError(EmbeddingError):
    """Raised when an input text exceeds the model's maximum sequence length."""


class InvalidEmbeddingError(EmbeddingError):
    """Raised when input text is invalid or generated vectors fail validation."""
