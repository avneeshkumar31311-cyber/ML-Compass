"""Custom exceptions for grounded quiz generation and evaluation."""


class QuizError(Exception):
    """Base exception for quiz generation and evaluation errors."""


class InvalidQuizRequestError(QuizError):
    """Raised when quiz configuration or input arguments are invalid."""


class InsufficientQuizContextError(QuizError):
    """Raised when retrieved chunks are insufficient to generate a grounded quiz."""


class QuizGenerationError(QuizError):
    """Raised when Gemini fails to return a valid grounded quiz payload."""


class QuizEvaluationError(QuizError):
    """Raised when quiz submission or scoring fails validation."""
