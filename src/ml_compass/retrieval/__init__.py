"""Public interface for dense retrieval in ML Compass."""

from src.ml_compass.retrieval.dense_retriever import DenseRetriever
from src.ml_compass.retrieval.exceptions import (
    InvalidRetrievalRequestError,
    RetrievalError,
)
from src.ml_compass.retrieval.models import RetrievedChunk

__all__ = [
    "DenseRetriever",
    "InvalidRetrievalRequestError",
    "RetrievalError",
    "RetrievedChunk",
]
