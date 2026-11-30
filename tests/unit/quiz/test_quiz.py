"""Unit tests for src/ml_compass/quiz/ (models, generator, service, evaluator)."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.quiz import (
    GeminiQuizGenerator,
    InsufficientQuizContextError,
    QuizCitation,
    QuizConfig,
    QuizEvaluationError,
    QuizGenerationError,
    QuizQuestion,
    QuizService,
    QuizSet,
    evaluate_quiz,
)
from src.ml_compass.retrieval.models import RetrievedChunk


def _retrieved(idx: int, source: str = "ml.pdf", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"doc1::p{page}::c{idx}",
        chunk=TextChunk(
            text=f"Gradient descent updates parameters iteratively (chunk {idx}).",
            source=source,
            page_number=page,
            chunk_index=idx,
            document_id="a" * 64,
        ),
        rank=idx,
        distance=0.1,
        similarity_score=0.9,
    )


class _FakeModels:
    def __init__(self, response_text: str, *, error: Exception | None = None) -> None:
        self.response_text = response_text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.response_text)


class _FakeQuizClient:
    def __init__(self, response_text: str, *, error: Exception | None = None) -> None:
        self.models = _FakeModels(response_text, error=error)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_quiz_config_and_question_validation() -> None:
    """QuizConfig and QuizQuestion enforce bounds, options, and citations."""
    cfg = QuizConfig(document_ids=("a" * 64,), difficulty="Hard", question_count=5, question_type="Mixed")
    assert cfg.question_count == 5

    with pytest.raises(ValueError):
        QuizConfig(document_ids=())
    with pytest.raises(ValueError):
        QuizConfig(document_ids=("a" * 64,), difficulty="Impossible")
    with pytest.raises(ValueError):
        QuizConfig(document_ids=("a" * 64,), question_count=11)

    citation = QuizCitation("[S1]", "doc1::p1::c1", "ml.pdf", 1, 1)
    with pytest.raises(ValueError):
        QuizQuestion(
            question_id="Q1",
            question_type="True/False",
            prompt="Is GD iterative?",
            options=("Yes", "No"),
            correct_answer="Yes",
            explanation="Because it steps iteratively.",
            citations=(citation,),
        )


def test_gemini_quiz_generator_model_thinking_and_json_parsing() -> None:
    """GeminiQuizGenerator sets LOW/MINIMAL thinking, parses fenced JSON, and verifies citations."""
    from google.genai import types

    assert (
        GeminiQuizGenerator._build_config("gemini-3.8-flash").thinking_config.thinking_level
        == types.ThinkingLevel.LOW
    )
    assert (
        GeminiQuizGenerator._build_config("gemini-3.6-flash").thinking_config.thinking_level
        == types.ThinkingLevel.MINIMAL
    )

    payload = {
        "questions": [
            {
                "question_type": "Multiple Choice",
                "prompt": "What does gradient descent minimize?",
                "options": ["Loss function", "Batch size", "Learning rate", "Epochs"],
                "correct_answer": "Loss function",
                "explanation": "Gradient descent minimizes a differentiable loss function.",
                "citations": ["[S1]"],
            },
            {
                "question_type": "True/False",
                "prompt": "Gradient descent is iterative.",
                "options": ["True", "False"],
                "correct_answer": "True",
                "explanation": "It updates parameters at each step.",
                "citations": ["[S1]"],
            },
        ]
    }
    fenced = f"```json\n{json.dumps(payload)}\n```"
    client = _FakeQuizClient(fenced)
    gen = GeminiQuizGenerator(model_name="gemini-3.8-flash", client=client, load_env=False)

    cfg = QuizConfig(document_ids=("a" * 64,), question_count=2, question_type="Mixed")
    quiz_set = gen.generate_quiz(cfg, [_retrieved(1, page=3)])

    assert len(quiz_set.questions) == 2
    assert quiz_set.questions[0].citations[0].source == "ml.pdf"
    assert quiz_set.questions[0].citations[0].page_number == 3
    assert quiz_set.questions[1].options == ("True", "False")


def test_gemini_quiz_generator_rejects_bad_json_and_unknown_citations() -> None:
    """Malformed JSON or unknown citation markers raise QuizGenerationError."""
    cfg = QuizConfig(document_ids=("a" * 64,), question_count=1)
    chunk = _retrieved(1)

    bad_json_gen = GeminiQuizGenerator(
        client=_FakeQuizClient("not-json"), load_env=False
    )
    with pytest.raises(QuizGenerationError):
        bad_json_gen.generate_quiz(cfg, [chunk])

    bad_cite_payload = json.dumps(
        {
            "questions": [
                {
                    "question_type": "True/False",
                    "prompt": "Test?",
                    "options": ["True", "False"],
                    "correct_answer": "True",
                    "explanation": "Exp.",
                    "citations": ["[S99]"],
                }
            ]
        }
    )
    bad_cite_gen = GeminiQuizGenerator(
        client=_FakeQuizClient(bad_cite_payload), load_env=False
    )
    with pytest.raises(QuizGenerationError):
        bad_cite_gen.generate_quiz(cfg, [chunk])


def test_quiz_service_and_evaluate_quiz() -> None:
    """QuizService forwards document_ids, abstains on empty retrieval, and evaluate_quiz scores."""

    class _FakeRetriever:
        def __init__(self, chunks: tuple[RetrievedChunk, ...]) -> None:
            self.chunks = chunks
            self.calls: list[dict[str, Any]] = []

        def retrieve(self, query: str, *, top_k: int = 5, document_ids: Any = None) -> tuple[RetrievedChunk, ...]:
            self.calls.append({"query": query, "top_k": top_k, "document_ids": document_ids})
            return self.chunks

    cfg = QuizConfig(document_ids=("a" * 64, "b" * 64), question_count=2, topic="Optimization")
    empty_service = QuizService(
        retriever=_FakeRetriever(()),  # type: ignore[arg-type]
        generator=GeminiQuizGenerator(client=_FakeQuizClient("{}"), load_env=False),
    )
    with pytest.raises(InsufficientQuizContextError):
        empty_service.generate_quiz(cfg)

    payload = json.dumps(
        {
            "questions": [
                {
                    "question_type": "Multiple Choice",
                    "prompt": "Q1?",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer": "A",
                    "explanation": "A is right.",
                    "citations": ["[S1]"],
                },
                {
                    "question_type": "True/False",
                    "prompt": "Q2?",
                    "options": ["True", "False"],
                    "correct_answer": "True",
                    "explanation": "True is right.",
                    "citations": ["[S1]"],
                },
            ]
        }
    )
    ret = _FakeRetriever((_retrieved(1),))
    service = QuizService(
        retriever=ret,  # type: ignore[arg-type]
        generator=GeminiQuizGenerator(client=_FakeQuizClient(payload), load_env=False),
    )
    quiz_set = service.generate_quiz(cfg)
    assert ret.calls[0]["document_ids"] == ("a" * 64, "b" * 64)

    result = evaluate_quiz(quiz_set, {"Q1": "A", "Q2": "False"})
    assert result.score == 1
    assert result.total == 2
    assert result.percentage == 50.0
    assert result.correct_count == 1
    assert result.incorrect_count == 1

    with pytest.raises(QuizEvaluationError):
        evaluate_quiz(quiz_set, {"Q1": "A"})


def test_gemini_quiz_generator_configures_finite_http_timeout_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_client sets 25s timeout, 2 retry attempts, and transient-only retry codes."""
    from google import genai
    from google.genai import types
    from src.ml_compass.quiz.quiz_generator import (
        DEFAULT_QUIZ_RETRY_ATTEMPTS,
        DEFAULT_REQUEST_TIMEOUT_MS,
    )

    assert DEFAULT_REQUEST_TIMEOUT_MS == 25_000
    assert DEFAULT_QUIZ_RETRY_ATTEMPTS == 2

    captured: list[Any] = []

    def _spy_client(*, api_key: str, http_options: Any = None) -> _FakeQuizClient:
        captured.append(http_options)
        return _FakeQuizClient("{}")

    monkeypatch.setattr(genai, "Client", _spy_client)
    gen = GeminiQuizGenerator(api_key="test-key", load_env=False)
    gen._get_client()

    assert len(captured) == 1
    assert isinstance(captured[0], types.HttpOptions)
    assert captured[0].timeout == 25_000
    assert captured[0].retry_options.attempts == 2
    retry_codes = set(captured[0].retry_options.http_status_codes)
    assert {429, 500, 503}.issubset(retry_codes)
    assert not ({400, 401, 403, 404} & retry_codes)


def _sdk_api_error(code: int, status: str, message: str) -> Exception:
    from google.genai import errors

    payload = {"error": {"code": code, "status": status, "message": message}}
    if code >= 500:
        return errors.ServerError(code, payload)
    return errors.ClientError(code, payload)


@pytest.mark.parametrize(
    ("error", "expected_fragment", "expected_log_code"),
    [
        (TimeoutError("Request timed out"), "timed out", "code=None"),
        (_sdk_api_error(400, "INVALID_ARGUMENT", "Unsupported field AIzaSecretKey12345"), "http 400", "code=400"),
        (_sdk_api_error(401, "UNAUTHENTICATED", "Bad key SUPER_SECRET_KEY_XYZ"), "401/403", "code=401"),
        (_sdk_api_error(403, "PERMISSION_DENIED", "Forbidden for SUPER_SECRET_KEY_XYZ"), "401/403", "code=403"),
        (_sdk_api_error(404, "NOT_FOUND", "Model not found"), "http 404", "code=404"),
        (_sdk_api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded"), "429", "code=429"),
        (_sdk_api_error(500, "INTERNAL", "Internal server error"), "http 500", "code=500"),
        (_sdk_api_error(503, "UNAVAILABLE", "Service unavailable"), "503", "code=503"),
        (ConnectionError("Connection reset"), "connection", "code=None"),
    ],
)
def test_gemini_quiz_generator_classifies_sdk_errors_logs_codes_and_redacts_keys(
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    expected_fragment: str,
    expected_log_code: str,
) -> None:
    """SDK errors log HTTP code/status, preserve __cause__, and redact API keys."""
    secret = "SUPER_SECRET_KEY_XYZ"
    gen = GeminiQuizGenerator(
        api_key=secret,
        client=_FakeQuizClient("{}", error=error),
        load_env=False,
        timeout_ms=25_000,
    )
    cfg = QuizConfig(document_ids=("a" * 64,), question_count=1)
    with caplog.at_level(logging.WARNING, logger="ml_compass.quiz"):
        with pytest.raises(QuizGenerationError) as exc_info:
            gen.generate_quiz(cfg, [_retrieved(1)])

    msg = str(exc_info.value)
    assert expected_fragment in msg.lower()
    assert exc_info.value.__cause__ is error
    assert secret not in msg
    assert "AIzaSecretKey12345" not in msg
    assert "GEMINI_REQUEST_FAILED" in caplog.text
    assert expected_log_code in caplog.text
    assert secret not in caplog.text
    assert "AIzaSecretKey12345" not in caplog.text


def test_quiz_generation_emits_diagnostic_stage_markers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """QuizService + GeminiQuizGenerator emit all backend stage markers safely."""
    payload = json.dumps(
        {
            "questions": [
                {
                    "question_type": "True/False",
                    "prompt": "GD is iterative.",
                    "options": ["True", "False"],
                    "correct_answer": "True",
                    "explanation": "It iterates.",
                    "citations": ["[S1]"],
                }
            ]
        }
    )

    class _Ret:
        def retrieve(self, *args: Any, **kwargs: Any) -> tuple[RetrievedChunk, ...]:
            return (_retrieved(1),)

    service = QuizService(
        retriever=_Ret(),  # type: ignore[arg-type]
        generator=GeminiQuizGenerator(client=_FakeQuizClient(payload), load_env=False),
    )
    cfg = QuizConfig(document_ids=("a" * 64,), question_count=1)

    with caplog.at_level(logging.INFO, logger="ml_compass.quiz"):
        service.generate_quiz(cfg)

    log_text = caplog.text
    for marker in (
        "RETRIEVAL_STARTED",
        "RETRIEVAL_COMPLETED",
        "PROMPT_CONSTRUCTION_STARTED",
        "PROMPT_CONSTRUCTION_COMPLETED",
        "GEMINI_CLIENT_INITIALIZED",
        "GEMINI_REQUEST_STARTED",
        "GEMINI_RESPONSE_RECEIVED",
        "JSON_PARSING_COMPLETED",
        "QUIZ_VALIDATION_COMPLETED",
    ):
        assert marker in log_text
