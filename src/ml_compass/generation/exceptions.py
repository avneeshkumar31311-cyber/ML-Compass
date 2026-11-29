"""Custom exception hierarchy for grounded answer generation in ML Compass."""


class GenerationError(Exception):
    """Base exception for errors encountered during answer generation."""


class MissingConfigurationError(GenerationError):
    """Raised when required Gemini API configuration is missing or blank."""


class InvalidGenerationRequestError(GenerationError):
    """Raised when a user question or generation parameter is invalid."""


class LLMGenerationError(GenerationError):
    """Raised when the Gemini API fails or returns an empty/unusable response."""


class InvalidCitationError(GenerationError):
    """Raised when the model cites an unknown or invalid source marker."""
