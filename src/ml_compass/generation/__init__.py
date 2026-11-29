"""Public interface for grounded RAG answer generation in ML Compass."""

from src.ml_compass.generation.exceptions import (
    GenerationError,
    InvalidCitationError,
    InvalidGenerationRequestError,
    LLMGenerationError,
    MissingConfigurationError,
)
from src.ml_compass.generation.gemini_generator import (
    DEFAULT_GEMINI_MODEL,
    GeminiAnswerGenerator,
    build_context_prompt,
)
from src.ml_compass.generation.models import GroundedAnswer, SourceCitation
from src.ml_compass.generation.rag_service import GroundedRAGService

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "GeminiAnswerGenerator",
    "GenerationError",
    "GroundedAnswer",
    "GroundedRAGService",
    "InvalidCitationError",
    "InvalidGenerationRequestError",
    "LLMGenerationError",
    "MissingConfigurationError",
    "SourceCitation",
    "build_context_prompt",
]
