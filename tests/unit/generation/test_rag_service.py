"""Unit tests for GroundedRAGService (src/ml_compass/generation/rag_service.py)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.generation import (
    GeminiAnswerGenerator,
    GroundedAnswer,
    GroundedRAGService,
    InvalidGenerationRequestError,
)
from src.ml_compass.retrieval.models import RetrievedChunk


def _sample_retrieved() -> RetrievedChunk:
    return RetrievedChunk(
        id="opt.pdf::p4::c1",
        chunk=TextChunk(
            text="Gradient descent updates parameters using negative gradients.",
            source="opt.pdf",
            page_number=4,
            chunk_index=1,
        ),
        rank=1,
        distance=0.15,
        similarity_score=0.85,
    )


class _SpyRetriever:
    def __init__(self, results: tuple[RetrievedChunk, ...], call_log: list[str]) -> None:
        self._results = results
        self._call_log = call_log
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        source: str | None = None,
    ) -> tuple[RetrievedChunk, ...]:
        self._call_log.append("retrieve")
        self.calls.append({"query": query, "top_k": top_k, "source": source})
        return self._results


class _SpyClient:
    def __init__(self, response_text: str, call_log: list[str]) -> None:
        self._call_log = call_log
        self.closed = False
        self.generate_calls = 0

        class _Models:
            def __init__(self, outer: _SpyClient) -> None:
                self._outer = outer

            def generate_content(self, **_: Any) -> Any:
                self._outer._call_log.append("generate")
                self._outer.generate_calls += 1
                return SimpleNamespace(text=response_text)

        self.models = _Models(self)

    def close(self) -> None:
        self.closed = True


def test_rag_service_rejects_none_dependencies_and_invalid_requests() -> None:
    """None dependencies, blank questions, and invalid top_k raise InvalidGenerationRequestError."""
    call_log: list[str] = []
    spy_ret = _SpyRetriever((), call_log)
    spy_gen = GeminiAnswerGenerator(client=_SpyClient("ok", call_log), load_env=False)

    with pytest.raises(InvalidGenerationRequestError):
        GroundedRAGService(None, spy_gen)  # type: ignore[arg-type]
    with pytest.raises(InvalidGenerationRequestError):
        GroundedRAGService(spy_ret, None)  # type: ignore[type-var,arg-type]

    service = GroundedRAGService(spy_ret, spy_gen)  # type: ignore[arg-type]
    with pytest.raises(InvalidGenerationRequestError):
        service.answer_question("   ")
    with pytest.raises(InvalidGenerationRequestError):
        service.answer_question("Valid?", top_k=0)
    with pytest.raises(InvalidGenerationRequestError):
        service.answer_question("Valid?", top_k=True)  # type: ignore[arg-type]


def test_rag_service_abstains_without_calling_gemini_when_no_chunks_retrieved() -> None:
    """Empty retrieval returns abstention GroundedAnswer without calling Gemini."""
    call_log: list[str] = []
    spy_ret = _SpyRetriever((), call_log)
    spy_client = _SpyClient("Should not be called", call_log)
    generator = GeminiAnswerGenerator(client=spy_client, load_env=False)
    service = GroundedRAGService(spy_ret, generator)  # type: ignore[arg-type]

    result = service.answer_question("What is quantum gravity?", top_k=3)

    assert isinstance(result, GroundedAnswer)
    assert result.is_abstention is True
    assert result.citations == ()
    assert result.retrieved_chunks == ()
    assert spy_client.generate_calls == 0
    assert call_log == ["retrieve"]


def test_rag_service_orchestrates_retrieval_then_generation_and_closes() -> None:
    """answer_question calls retriever then generator, preserving citations and cleanup."""
    call_log: list[str] = []
    chunk = _sample_retrieved()
    spy_ret = _SpyRetriever((chunk,), call_log)
    spy_client = _SpyClient(
        "Gradient descent updates parameters using negative gradients [S1].",
        call_log,
    )
    generator = GeminiAnswerGenerator(
        client=spy_client,
        model_name="gemini-3.8-flash",
        load_env=False,
    )
    service = GroundedRAGService(spy_ret, generator)  # type: ignore[arg-type]

    result = service.answer_question(
        "How does gradient descent work?",
        top_k=4,
        source="opt.pdf",
    )

    assert call_log == ["retrieve", "generate"]
    assert spy_ret.calls == [
        {"query": "How does gradient descent work?", "top_k": 4, "source": "opt.pdf"}
    ]
    assert result.is_abstention is False
    assert result.retrieved_chunks == (chunk,)
    assert len(result.citations) == 1
    assert result.citations[0].source == "opt.pdf"
    assert result.citations[0].page_number == 4

    service.close()
    assert spy_client.closed is True


def test_rag_service_propagates_model_abstention_and_api_errors() -> None:
    """Model abstention and LLMGenerationError propagate cleanly without masking."""
    from src.ml_compass.generation import LLMGenerationError

    call_log: list[str] = []
    chunk = _sample_retrieved()
    spy_ret = _SpyRetriever((chunk,), call_log)

    abstaining_client = _SpyClient(
        "INSUFFICIENT_CONTEXT: The retrieved chunk does not answer this.",
        call_log,
    )
    service = GroundedRAGService(
        spy_ret,  # type: ignore[arg-type]
        GeminiAnswerGenerator(client=abstaining_client, load_env=False),
    )
    res = service.answer_question("What is dropout?")
    assert res.is_abstention is True
    assert res.citations == ()
    assert res.retrieved_chunks == (chunk,)

    class _FailingClient(_SpyClient):
        def __init__(self) -> None:
            super().__init__("", call_log)

            class _FailingModels:
                def generate_content(self, **_: Any) -> Any:
                    raise RuntimeError("503 service unavailable")

            self.models = _FailingModels()  # type: ignore[assignment]

    failing_service = GroundedRAGService(
        spy_ret,  # type: ignore[arg-type]
        GeminiAnswerGenerator(client=_FailingClient(), load_env=False),
    )
    with pytest.raises(LLMGenerationError):
        failing_service.answer_question("What is gradient descent?")
