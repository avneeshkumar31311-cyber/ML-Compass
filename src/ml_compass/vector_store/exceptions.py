"""Custom exception hierarchy for persistent vector storage in ML Compass."""


class VectorStoreError(Exception):
    """Base exception for errors encountered in the vector store layer."""


class CollectionCompatibilityError(VectorStoreError):
    """Raised when an existing collection's model or dimension metadata mismatches."""


class InvalidVectorError(VectorStoreError):
    """Raised when vectors or chunk/vector pairings fail validation."""
