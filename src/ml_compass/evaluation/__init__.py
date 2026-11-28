"""Public interface for retrieval evaluation in ML Compass."""

from src.ml_compass.evaluation.exceptions import (
    EvaluationError,
    InvalidEvaluationRequestError,
)
from src.ml_compass.evaluation.models import (
    EvaluationQuery,
    QueryEvaluationResult,
    RetrievalEvaluationReport,
    RetrievalMetrics,
)
from src.ml_compass.evaluation.retrieval_evaluator import RetrievalEvaluator
from src.ml_compass.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

__all__ = [
    "EvaluationError",
    "EvaluationQuery",
    "InvalidEvaluationRequestError",
    "QueryEvaluationResult",
    "RetrievalEvaluationReport",
    "RetrievalEvaluator",
    "RetrievalMetrics",
    "calculate_retrieval_metrics",
    "hit_rate_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
]
