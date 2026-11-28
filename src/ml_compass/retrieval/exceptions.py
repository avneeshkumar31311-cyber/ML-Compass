"""Custom exception hierarchy for dense retrieval in ML Compass."""


class RetrievalError(Exception):
    """Base exception for errors encountered during retrieval."""


class InvalidRetrievalRequestError(RetrievalError):
    """Raised when retrieval inputs or configuration arguments are invalid."""
