"""Unit and integration tests for RetrievalEvaluator (src/ml_compass/evaluation/retrieval_evaluator.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.embeddings import SentenceTransformerEmbedder
from src.ml_compass.evaluation import (
    EvaluationError,
    EvaluationQuery,
    InvalidEvaluationRequestError,
    QueryEvaluationResult,
    RetrievalEvaluationReport,
    RetrievalEvaluator,
)
from src.ml_compass.retrieval import DenseRetriever, RetrievedChunk
from src.ml_compass.vector_store import ChromaVectorStore


class _SpyRetriever:
    """Lightweight spy retriever returning preconfigured results by query string."""

    def __init__(
        self,
        responses: dict[str, tuple[RetrievedChunk, ...]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._responses = responses or {}
        self._error = error
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, *, top_k: int = 5) -> tuple[RetrievedChunk, ...]:
        self.calls.append((query, top_k))
        if self._error is not None:
            raise self._error
        return self._responses.get(query, ())


def _make_retrieved(chunk_id: str, rank: int, source: str = "doc.pdf") -> RetrievedChunk:
    chunk = TextChunk(
        text=f"Content for {chunk_id}",
        source=source,
        page_number=rank,
        chunk_index=1,
    )
    return RetrievedChunk(
        id=chunk_id,
        chunk=chunk,
        rank=rank,
        distance=0.1 * rank,
        similarity_score=1.0 - (0.1 * rank),
    )


# ---------------------------------------------------------------------------
# Constructor & request validation
# ---------------------------------------------------------------------------


def test_evaluator_rejects_none_retriever() -> None:
    """None retriever raises InvalidEvaluationRequestError."""
    with pytest.raises(InvalidEvaluationRequestError, match="retriever"):
        RetrievalEvaluator(None)  # type: ignore[arg-type]


def test_evaluator_rejects_empty_and_invalid_datasets() -> None:
    """Empty, non-iterable, or invalid-item query datasets raise InvalidEvaluationRequestError."""
    evaluator = RetrievalEvaluator(_SpyRetriever())  # type: ignore[arg-type]

    with pytest.raises(InvalidEvaluationRequestError):
        evaluator.evaluate([])
    with pytest.raises(InvalidEvaluationRequestError):
        evaluator.evaluate("not-a-query-list")  # type: ignore[arg-type]
    with pytest.raises(InvalidEvaluationRequestError):
        evaluator.evaluate(["invalid-item"])  # type: ignore[list-item]


def test_evaluator_rejects_duplicate_query_ids_and_invalid_k() -> None:
    """Duplicate query_ids and invalid k values raise InvalidEvaluationRequestError."""
    evaluator = RetrievalEvaluator(_SpyRetriever())  # type: ignore[arg-type]
    q1 = EvaluationQuery("q1", "First query", frozenset({"c1"}))
    q1_dup = EvaluationQuery("q1", "Duplicate ID query", frozenset({"c2"}))

    with pytest.raises(InvalidEvaluationRequestError, match="Duplicate query_id"):
        evaluator.evaluate([q1, q1_dup], k=2)

    for bad_k in (0, -1, True, 1.5, "2"):
        with pytest.raises(InvalidEvaluationRequestError):
            evaluator.evaluate([q1], k=bad_k)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Forwarding, macro-average, generator support, and error propagation
# ---------------------------------------------------------------------------


def test_evaluator_macro_average_exact_numerical_verification() -> None:
    """Verify exact equal-weighted macro averages for two queries at K=2."""
    r1 = _make_retrieved("relevant-A", rank=1)
    spy = _SpyRetriever(responses={"Query one": (r1,), "Query two": ()})
    evaluator = RetrievalEvaluator(spy)  # type: ignore[arg-type]

    q1 = EvaluationQuery("q1", "Query one", frozenset({"relevant-A"}))
    q2 = EvaluationQuery("q2", "Query two", frozenset({"relevant-B"}))

    # Pass as a generator to verify iterable/generator support.
    report = evaluator.evaluate((q for q in (q1, q2)), k=2)

    assert isinstance(report, RetrievalEvaluationReport)
    assert report.k == 2
    assert report.query_count == 2
    assert spy.calls == [("Query one", 2), ("Query two", 2)]

    res1, res2 = report.query_results
    assert isinstance(res1, QueryEvaluationResult)
    assert res1.retrieved == (r1,)
    assert res1.metrics.precision_at_k == pytest.approx(0.5)
    assert res1.metrics.recall_at_k == pytest.approx(1.0)
    assert res1.metrics.reciprocal_rank_at_k == pytest.approx(1.0)
    assert res1.metrics.hit_rate_at_k == 1.0

    assert res2.retrieved == ()
    assert res2.metrics.precision_at_k == 0.0
    assert res2.metrics.recall_at_k == 0.0
    assert res2.metrics.reciprocal_rank_at_k == 0.0
    assert res2.metrics.hit_rate_at_k == 0.0

    assert report.mean_metrics.precision_at_k == pytest.approx(0.25)
    assert report.mean_metrics.recall_at_k == pytest.approx(0.5)
    assert report.mean_metrics.reciprocal_rank_at_k == pytest.approx(0.5)
    assert report.mean_metrics.hit_rate_at_k == pytest.approx(0.5)


def test_evaluator_propagates_retriever_exceptions_unchanged() -> None:
    """Underlying DenseRetriever errors are not swallowed or wrapped."""
    custom_error = RuntimeError("retriever failure")
    spy = _SpyRetriever(error=custom_error)
    evaluator = RetrievalEvaluator(spy)  # type: ignore[arg-type]

    q = EvaluationQuery("q1", "Test query", frozenset({"c1"}))
    with pytest.raises(RuntimeError, match="retriever failure"):
        evaluator.evaluate([q], k=3)


def test_evaluation_exception_hierarchy() -> None:
    """InvalidEvaluationRequestError inherits from EvaluationError."""
    assert issubclass(InvalidEvaluationRequestError, EvaluationError)


# ---------------------------------------------------------------------------
# Integration test: Fake Embedder -> DenseRetriever -> ChromaVectorStore -> RetrievalEvaluator
# ---------------------------------------------------------------------------


class _DeterministicFakeModel:
    """Fake SentenceTransformer mapping known query strings to deterministic vectors."""

    def __init__(self, query_vectors: dict[str, np.ndarray], dim: int = 4) -> None:
        self._query_vectors = query_vectors
        self._dim = dim
        self.max_seq_length = 128
        self.tokenizer = self

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

    def encode_query(
        self,
        text: str,
        *,
        show_progress_bar: bool,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        return self._query_vectors[text]


def test_integration_evaluator_with_dense_retriever_and_chroma_store(
    tmp_path: Path,
) -> None:
    """End-to-end evaluation wiring using real ChromaVectorStore backed by tmp_path."""
    c1 = TextChunk(
        text="Gradient descent updates weights iteratively.",
        source="optimization.pdf",
        page_number=4,
        chunk_index=1,
    )
    c2 = TextChunk(
        text="Learning rate scales gradient descent steps.",
        source="optimization.pdf",
        page_number=5,
        chunk_index=1,
    )
    c3 = TextChunk(
        text="Decision trees split features by information gain.",
        source="trees.pdf",
        page_number=2,
        chunk_index=1,
    )

    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    q_opt = "How does gradient descent work?"
    q_trees = "How do decision trees split?"
    fake_model = _DeterministicFakeModel({q_opt: v1, q_trees: v3}, dim=4)
    embedder = SentenceTransformerEmbedder(model=fake_model)

    store = ChromaVectorStore(
        persist_directory=tmp_path / "eval_chroma",
        embedding_dimension=4,
    )
    try:
        store.upsert_chunks([c1, c2, c3], np.vstack([v1, v2, v3]))
        retriever = DenseRetriever(embedder, store)
        evaluator = RetrievalEvaluator(retriever)

        queries = [
            EvaluationQuery(
                query_id="opt-1",
                query=q_opt,
                relevant_chunk_ids=frozenset(
                    {"optimization.pdf::p4::c1", "optimization.pdf::p5::c1"}
                ),
            ),
            EvaluationQuery(
                query_id="tree-1",
                query=q_trees,
                relevant_chunk_ids=frozenset({"trees.pdf::p2::c1"}),
            ),
        ]

        report = evaluator.evaluate(queries, k=2)

        assert report.k == 2
        assert report.query_count == 2

        opt_res, tree_res = report.query_results
        assert [r.id for r in opt_res.retrieved] == [
            "optimization.pdf::p4::c1",
            "optimization.pdf::p5::c1",
        ]
        assert opt_res.retrieved[0].chunk == c1
        assert opt_res.metrics.precision_at_k == pytest.approx(1.0)
        assert opt_res.metrics.recall_at_k == pytest.approx(1.0)
        assert opt_res.metrics.reciprocal_rank_at_k == pytest.approx(1.0)
        assert opt_res.metrics.hit_rate_at_k == 1.0

        assert tree_res.retrieved[0].id == "trees.pdf::p2::c1"
        assert tree_res.retrieved[0].chunk == c3
        assert tree_res.metrics.precision_at_k == pytest.approx(0.5)
        assert tree_res.metrics.recall_at_k == pytest.approx(1.0)
        assert tree_res.metrics.reciprocal_rank_at_k == pytest.approx(1.0)
        assert tree_res.metrics.hit_rate_at_k == 1.0

        assert report.mean_metrics.precision_at_k == pytest.approx(0.75)
        assert report.mean_metrics.recall_at_k == pytest.approx(1.0)
        assert report.mean_metrics.reciprocal_rank_at_k == pytest.approx(1.0)
        assert report.mean_metrics.hit_rate_at_k == pytest.approx(1.0)
    finally:
        store.close()
