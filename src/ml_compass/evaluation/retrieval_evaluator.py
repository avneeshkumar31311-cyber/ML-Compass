"""Retrieval evaluation runner using the existing DenseRetriever."""

from __future__ import annotations

from collections.abc import Iterable

from src.ml_compass.evaluation.exceptions import InvalidEvaluationRequestError
from src.ml_compass.evaluation.models import (
    EvaluationQuery,
    QueryEvaluationResult,
    RetrievalEvaluationReport,
    RetrievalMetrics,
)
from src.ml_compass.evaluation.retrieval_metrics import calculate_retrieval_metrics
from src.ml_compass.retrieval.dense_retriever import DenseRetriever


class RetrievalEvaluator:
    """Evaluate ``DenseRetriever`` against a labeled set of ``EvaluationQuery`` items."""

    def __init__(self, retriever: DenseRetriever) -> None:
        """Initialize the evaluator with an injected ``DenseRetriever``."""
        if retriever is None:
            raise InvalidEvaluationRequestError("retriever must not be None.")
        self._retriever = retriever

    def evaluate(
        self,
        queries: Iterable[EvaluationQuery],
        *,
        k: int = 5,
    ) -> RetrievalEvaluationReport:
        """Run retrieval on all labeled queries and compute macro-averaged metrics.

        Args:
            queries: Non-empty iterable of ``EvaluationQuery`` objects with
                     unique ``query_id`` values.
            k:       Positive integer cutoff rank (``top_k`` passed to
                     ``DenseRetriever.retrieve``).

        Returns:
            ``RetrievalEvaluationReport`` containing per-query results and
            equal-weighted macro-average metrics.

        Raises:
            InvalidEvaluationRequestError: If ``k``, ``queries``, query types,
                or duplicate ``query_id`` values are invalid.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise InvalidEvaluationRequestError(
                f"k must be a positive integer, got {k!r}."
            )

        if isinstance(queries, (str, bytes)) or not isinstance(queries, Iterable):
            raise InvalidEvaluationRequestError(
                "queries must be a non-empty iterable of EvaluationQuery objects."
            )

        query_list = list(queries)
        if not query_list:
            raise InvalidEvaluationRequestError("queries must not be empty.")

        seen_ids: set[str] = set()
        for idx, item in enumerate(query_list):
            if not isinstance(item, EvaluationQuery):
                raise InvalidEvaluationRequestError(
                    f"queries[{idx}] must be an EvaluationQuery instance, "
                    f"got {type(item).__name__}."
                )
            if item.query_id in seen_ids:
                raise InvalidEvaluationRequestError(
                    f"Duplicate query_id detected: '{item.query_id}'."
                )
            seen_ids.add(item.query_id)

        results: list[QueryEvaluationResult] = []
        for eq in query_list:
            retrieved = self._retriever.retrieve(eq.query, top_k=k)
            retrieved_ids = [chunk.id for chunk in retrieved]
            metrics = calculate_retrieval_metrics(
                retrieved_ids, eq.relevant_chunk_ids, k
            )
            results.append(
                QueryEvaluationResult(
                    query_id=eq.query_id,
                    query=eq.query,
                    retrieved=retrieved,
                    metrics=metrics,
                )
            )

        count = len(results)
        mean_metrics = RetrievalMetrics(
            precision_at_k=sum(r.metrics.precision_at_k for r in results) / count,
            recall_at_k=sum(r.metrics.recall_at_k for r in results) / count,
            reciprocal_rank_at_k=sum(
                r.metrics.reciprocal_rank_at_k for r in results
            )
            / count,
            hit_rate_at_k=sum(r.metrics.hit_rate_at_k for r in results) / count,
        )

        return RetrievalEvaluationReport(
            k=k,
            query_results=tuple(results),
            mean_metrics=mean_metrics,
            query_count=count,
        )
