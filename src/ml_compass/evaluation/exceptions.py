"""Custom exception hierarchy for retrieval evaluation in ML Compass."""


class EvaluationError(Exception):
    """Base exception for errors encountered during retrieval evaluation."""


class InvalidEvaluationRequestError(EvaluationError):
    """Raised when evaluation queries, labels, or parameters are invalid."""
