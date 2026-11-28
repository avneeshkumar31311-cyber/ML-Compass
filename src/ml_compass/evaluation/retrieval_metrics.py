"""Pure retrieval evaluation metrics (Precision@K, Recall@K, MRR@K, Hit Rate@K).

This module is strictly pure Python with no dependencies on ChromaDB or
Sentence Transformers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.ml_compass.evaluation.exceptions import InvalidEvaluationRequestError
from src.ml_compass.evaluation.models import RetrievalMetrics


def _validate_k(k: int) -> int:
    """Validate that ``k`` is a positive integer (excluding booleans)."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise InvalidEvaluationRequestError(
            f"k must be a positive integer, got {k!r}."
        )
    return k


def _validate_id_collection(
    ids: Iterable[str],
    *,
    name: str,
    allow_empty: bool,
) -> list[str]:
    """Validate an iterable of non-empty string chunk IDs."""
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
        raise InvalidEvaluationRequestError(
            f"{name} must be an iterable of non-empty strings."
        )

    validated: list[str] = []
    for idx, item in enumerate(ids):
        if not isinstance(item, str) or not item.strip():
            raise InvalidEvaluationRequestError(
                f"{name}[{idx}] must be a non-empty, non-whitespace string."
            )
        validated.append(item)

    if not allow_empty and not validated:
        raise InvalidEvaluationRequestError(f"{name} must not be empty.")

    return validated


def _prepare_top_k_and_relevant(
    retrieved_ids: Sequence[str] | Iterable[str],
    relevant_ids: Iterable[str],
    k: int,
) -> tuple[list[str], frozenset[str], int]:
    """Validate inputs and return ``(top_k_list, relevant_set, k)``."""
    valid_k = _validate_k(k)
    retrieved_list = _validate_id_collection(
        retrieved_ids,
        name="retrieved_ids",
        allow_empty=True,
    )
    relevant_list = _validate_id_collection(
        relevant_ids,
        name="relevant_ids",
        allow_empty=False,
    )
    return retrieved_list[:valid_k], frozenset(relevant_list), valid_k


def precision_at_k(
    retrieved_ids: Sequence[str] | Iterable[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Unique relevant results in the first ``k`` divided by ``k``."""
    top_k, relevant_set, valid_k = _prepare_top_k_and_relevant(
        retrieved_ids, relevant_ids, k
    )
    if not top_k:
        return 0.0
    unique_top_k = dict.fromkeys(top_k)
    hits = sum(1 for cid in unique_top_k if cid in relevant_set)
    return hits / valid_k


def recall_at_k(
    retrieved_ids: Sequence[str] | Iterable[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Unique relevant results in the first ``k`` divided by total relevant IDs."""
    top_k, relevant_set, _ = _prepare_top_k_and_relevant(
        retrieved_ids, relevant_ids, k
    )
    if not top_k:
        return 0.0
    unique_top_k = dict.fromkeys(top_k)
    hits = sum(1 for cid in unique_top_k if cid in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank_at_k(
    retrieved_ids: Sequence[str] | Iterable[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Reciprocal of the 1-indexed rank of the first relevant hit within ``k``."""
    top_k, relevant_set, _ = _prepare_top_k_and_relevant(
        retrieved_ids, relevant_ids, k
    )
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant_set:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(
    retrieved_ids: Sequence[str] | Iterable[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Return ``1.0`` if any relevant ID appears in the first ``k``, else ``0.0``."""
    top_k, relevant_set, _ = _prepare_top_k_and_relevant(
        retrieved_ids, relevant_ids, k
    )
    return 1.0 if any(cid in relevant_set for cid in top_k) else 0.0


def calculate_retrieval_metrics(
    retrieved_ids: Sequence[str] | Iterable[str],
    relevant_ids: Iterable[str],
    k: int,
) -> RetrievalMetrics:
    """Compute Precision@K, Recall@K, MRR@K, and Hit Rate@K together."""
    top_k, relevant_set, valid_k = _prepare_top_k_and_relevant(
        retrieved_ids, relevant_ids, k
    )
    if not top_k:
        return RetrievalMetrics(
            precision_at_k=0.0,
            recall_at_k=0.0,
            reciprocal_rank_at_k=0.0,
            hit_rate_at_k=0.0,
        )

    unique_top_k = dict.fromkeys(top_k)
    hits = sum(1 for cid in unique_top_k if cid in relevant_set)

    reciprocal_rank = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant_set:
            reciprocal_rank = 1.0 / rank
            break

    return RetrievalMetrics(
        precision_at_k=hits / valid_k,
        recall_at_k=hits / len(relevant_set),
        reciprocal_rank_at_k=reciprocal_rank,
        hit_rate_at_k=1.0 if hits > 0 else 0.0,
    )
