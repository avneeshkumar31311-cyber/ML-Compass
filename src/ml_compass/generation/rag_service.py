"""Grounded RAG orchestration connecting DenseRetriever and GeminiAnswerGenerator."""

from __future__ import annotations

from collections.abc import Sequence

from src.ml_compass.generation.exceptions import InvalidGenerationRequestError
from src.ml_compass.generation.gemini_generator import GeminiAnswerGenerator
from src.ml_compass.generation.models import GroundedAnswer
from src.ml_compass.retrieval.dense_retriever import DenseRetriever

NO_CONTEXT_ABSTENTION_MESSAGE = (
    "Insufficient context: no relevant document chunks were retrieved to answer "
    "this question."
)


class GroundedRAGService:
    """Orchestrate dense retrieval and grounded Gemini answer generation."""

    def __init__(
        self,
        retriever: DenseRetriever,
        generator: GeminiAnswerGenerator,
    ) -> None:
        """Initialize the service with injected retriever and generator."""
        if retriever is None:
            raise InvalidGenerationRequestError("retriever must not be None.")
        if generator is None:
            raise InvalidGenerationRequestError("generator must not be None.")

        self._retriever = retriever
        self._generator = generator

    def answer_question(
        self,
        question: str,
        *,
        top_k: int = 5,
        source: str | None = None,
        document_id: str | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> GroundedAnswer:
        """Retrieve relevant chunks and generate a grounded, cited answer.

        If retrieval returns no chunks, returns an explicit abstention response
        without calling Gemini.
        """
        if not isinstance(question, str) or not question.strip():
            raise InvalidGenerationRequestError(
                "question must be a non-empty, non-whitespace string."
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise InvalidGenerationRequestError(
                f"top_k must be a positive integer, got {top_k!r}."
            )

        if document_ids is not None:
            retrieved_chunks = self._retriever.retrieve(
                question,
                top_k=top_k,
                source=source,
                document_ids=document_ids,
            )
        elif document_id is not None:
            retrieved_chunks = self._retriever.retrieve(
                question,
                top_k=top_k,
                source=source,
                document_id=document_id,
            )
        else:
            retrieved_chunks = self._retriever.retrieve(
                question,
                top_k=top_k,
                source=source,
            )
        if not retrieved_chunks:
            return GroundedAnswer(
                question=question.strip(),
                answer=NO_CONTEXT_ABSTENTION_MESSAGE,
                citations=(),
                retrieved_chunks=(),
                is_abstention=True,
                model_name=self._generator.model_name,
            )

        return self._generator.generate_answer(question, retrieved_chunks)

    def close(self) -> None:
        """Release generator resources safely."""
        self._generator.close()
