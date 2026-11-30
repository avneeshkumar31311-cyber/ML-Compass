"""Immutable data models for grounded quiz generation and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from src.ml_compass.retrieval.models import RetrievedChunk

DIFFICULTIES: tuple[str, ...] = ("Easy", "Medium", "Hard")
QUESTION_TYPES: tuple[str, ...] = ("Multiple Choice", "True/False", "Mixed")
INDIVIDUAL_QUESTION_TYPES: tuple[str, ...] = ("Multiple Choice", "True/False")
DEFAULT_QUESTION_COUNT = 5
MAX_QUESTION_COUNT = 10


def _require_non_empty_str(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty, non-whitespace string.")


def _require_positive_int(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer (>= 1).")


@dataclass(frozen=True, slots=True)
class QuizConfig:
    """Validated configuration for generating a grounded quiz."""

    document_ids: tuple[str, ...]
    difficulty: str = "Medium"
    question_count: int = DEFAULT_QUESTION_COUNT
    question_type: str = "Mixed"
    topic: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_ids, tuple) or not self.document_ids:
            raise ValueError("QuizConfig.document_ids must be a non-empty tuple.")
        for doc_id in self.document_ids:
            _require_non_empty_str(doc_id, "QuizConfig.document_ids[]")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(
                f"QuizConfig.difficulty must be one of {DIFFICULTIES}, got {self.difficulty!r}."
            )
        if (
            isinstance(self.question_count, bool)
            or not isinstance(self.question_count, int)
            or not (1 <= self.question_count <= MAX_QUESTION_COUNT)
        ):
            raise ValueError(
                f"QuizConfig.question_count must be between 1 and {MAX_QUESTION_COUNT}."
            )
        if self.question_type not in QUESTION_TYPES:
            raise ValueError(
                f"QuizConfig.question_type must be one of {QUESTION_TYPES}, got {self.question_type!r}."
            )
        if self.topic is not None and not isinstance(self.topic, str):
            raise ValueError("QuizConfig.topic must be a string or None.")


@dataclass(frozen=True, slots=True)
class QuizCitation:
    """Verified citation linking a quiz question back to a retrieved chunk."""

    marker: str
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int

    def __post_init__(self) -> None:
        _require_non_empty_str(self.marker, "QuizCitation.marker")
        _require_non_empty_str(self.chunk_id, "QuizCitation.chunk_id")
        _require_non_empty_str(self.source, "QuizCitation.source")
        _require_positive_int(self.page_number, "QuizCitation.page_number")
        _require_positive_int(self.chunk_index, "QuizCitation.chunk_index")


@dataclass(frozen=True, slots=True)
class QuizQuestion:
    """Single validated quiz question with answer options and provenance."""

    question_id: str
    question_type: str
    prompt: str
    options: tuple[str, ...]
    correct_answer: str
    explanation: str
    citations: tuple[QuizCitation, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.question_id, "QuizQuestion.question_id")
        if self.question_type not in INDIVIDUAL_QUESTION_TYPES:
            raise ValueError(
                f"QuizQuestion.question_type must be one of {INDIVIDUAL_QUESTION_TYPES}."
            )
        _require_non_empty_str(self.prompt, "QuizQuestion.prompt")
        _require_non_empty_str(self.correct_answer, "QuizQuestion.correct_answer")
        _require_non_empty_str(self.explanation, "QuizQuestion.explanation")

        if not isinstance(self.options, tuple):
            raise ValueError("QuizQuestion.options must be a tuple.")
        for opt in self.options:
            _require_non_empty_str(opt, "QuizQuestion.options[]")
        if len(set(self.options)) != len(self.options):
            raise ValueError("QuizQuestion.options must not contain duplicates.")

        if self.question_type == "Multiple Choice" and len(self.options) < 2:
            raise ValueError("Multiple Choice questions require at least 2 options.")
        if self.question_type == "True/False" and self.options != ("True", "False"):
            raise ValueError("True/False questions must have options ('True', 'False').")
        if self.correct_answer not in self.options:
            raise ValueError("QuizQuestion.correct_answer must match one of options.")

        if not isinstance(self.citations, tuple) or not self.citations:
            raise ValueError("QuizQuestion.citations must contain at least one QuizCitation.")
        if not all(isinstance(c, QuizCitation) for c in self.citations):
            raise ValueError("QuizQuestion.citations must contain only QuizCitation instances.")


@dataclass(frozen=True, slots=True)
class QuizSet:
    """Generated quiz containing validated questions and retrieved source chunks."""

    config: QuizConfig
    questions: tuple[QuizQuestion, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    model_name: str

    def __post_init__(self) -> None:
        if not isinstance(self.config, QuizConfig):
            raise ValueError("QuizSet.config must be a QuizConfig.")
        if not isinstance(self.questions, tuple) or not self.questions:
            raise ValueError("QuizSet.questions must be a non-empty tuple.")
        if not all(isinstance(q, QuizQuestion) for q in self.questions):
            raise ValueError("QuizSet.questions must contain only QuizQuestion instances.")
        if not isinstance(self.retrieved_chunks, tuple) or not self.retrieved_chunks:
            raise ValueError("QuizSet.retrieved_chunks must be a non-empty tuple.")
        _require_non_empty_str(self.model_name, "QuizSet.model_name")

        expected_by_marker = {
            f"[S{idx}]": chunk
            for idx, chunk in enumerate(self.retrieved_chunks, start=1)
        }
        for question in self.questions:
            for citation in question.citations:
                if citation.marker not in expected_by_marker:
                    raise ValueError(
                        f"QuizCitation marker {citation.marker!r} is unknown or out of range."
                    )
                expected = expected_by_marker[citation.marker]
                if (
                    citation.chunk_id != expected.id
                    or citation.source != expected.chunk.source
                    or citation.page_number != expected.chunk.page_number
                    or citation.chunk_index != expected.chunk.chunk_index
                ):
                    raise ValueError(
                        f"QuizCitation {citation.marker} does not match retrieved chunk provenance."
                    )


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """Evaluated outcome for a single submitted quiz question."""

    question: QuizQuestion
    user_answer: str
    is_correct: bool


@dataclass(frozen=True, slots=True)
class QuizResult:
    """Aggregated evaluation report for a completed quiz attempt."""

    quiz_set: QuizSet
    question_results: tuple[QuestionResult, ...]
    score: int
    total: int
    percentage: float
    correct_count: int
    incorrect_count: int
