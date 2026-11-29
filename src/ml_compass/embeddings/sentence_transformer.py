"""Sentence Transformers embedding wrapper for ML Compass.

Uses ``sentence-transformers/multi-qa-MiniLM-L6-cos-v1`` as the baseline
local semantic embedding model (384 dimensions, cosine-normalized, 512
word-piece max sequence length). The underlying model is imported and
loaded lazily on first embedding request so package imports remain fast
and side-effect free.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.ml_compass.embeddings.exceptions import (
    InputTooLongError,
    InvalidEmbeddingError,
    ModelLoadError,
)

DEFAULT_MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_MAX_SEQ_LENGTH = 512


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around SentenceTransformer for documents and queries."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 32,
        *,
        model: Any | None = None,
    ) -> None:
        """Configure the embedder without immediately loading the model.

        Args:
            model_name: Hugging Face / SentenceTransformers model identifier.
            device:     Target execution device (e.g. ``"cpu"``, ``"mps"``).
            batch_size: Batch size used when encoding document sequences.
            model:      Optional pre-constructed or mock model instance for
                        dependency injection in tests.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise InvalidEmbeddingError("model_name must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise InvalidEmbeddingError("device must be a non-empty string.")
        if batch_size <= 0:
            raise InvalidEmbeddingError(
                f"batch_size must be greater than zero, got {batch_size!r}."
            )

        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model = model

    @property
    def model_name(self) -> str:
        """Configured SentenceTransformer model name."""
        return self._model_name

    @property
    def embedding_dimension(self) -> int:
        """Expected embedding vector dimensionality."""
        if self._model is not None and hasattr(
            self._model, "get_embedding_dimension"
        ):
            dim = self._model.get_embedding_dimension()
            if dim is not None:
                return int(dim)
        if self._model_name == DEFAULT_MODEL_NAME:
            return DEFAULT_EMBEDDING_DIMENSION
        model = self._get_model()
        dim = model.get_embedding_dimension()
        if dim is None:
            raise InvalidEmbeddingError(
                f"Model '{self._model_name}' did not report an embedding dimension."
            )
        return int(dim)

    @property
    def max_seq_length(self) -> int:
        """Maximum supported input sequence length in tokens."""
        if self._model is not None and hasattr(self._model, "max_seq_length"):
            max_len = self._model.max_seq_length
            if max_len is not None:
                return int(max_len)
        if self._model_name == DEFAULT_MODEL_NAME:
            return DEFAULT_MAX_SEQ_LENGTH
        model = self._get_model()
        max_len = getattr(model, "max_seq_length", None)
        if max_len is None:
            raise InvalidEmbeddingError(
                f"Model '{self._model_name}' did not report a max_seq_length."
            )
        return int(max_len)

    def _get_model(self) -> Any:
        """Lazily import and instantiate SentenceTransformer on first use."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise ModelLoadError(
                "Failed to import sentence-transformers. Ensure it is installed."
            ) from exc

        try:
            self._model = SentenceTransformer(
                self._model_name,
                device=self._device,
                local_files_only=True,
            )
        except Exception:
            try:
                self._model = SentenceTransformer(
                    self._model_name,
                    device=self._device,
                )
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load SentenceTransformer model '{self._model_name}' "
                    f"on device '{self._device}'."
                ) from exc

        return self._model

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        """Ensure input sequence is non-empty and all entries contain text."""
        if isinstance(texts, str) or not isinstance(texts, Sequence):
            raise InvalidEmbeddingError(
                "texts must be a sequence of non-empty strings."
            )
        if len(texts) == 0:
            raise InvalidEmbeddingError("texts must not be empty.")

        validated: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise InvalidEmbeddingError(
                    f"Input text at index {idx} must be a non-empty, non-whitespace string."
                )
            validated.append(item)
        return validated

    def _validate_token_lengths(self, model: Any, texts: Sequence[str]) -> None:
        """Reject inputs exceeding the model's maximum supported token length."""
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return

        max_len = self.max_seq_length
        for idx, text in enumerate(texts):
            try:
                if hasattr(tokenizer, "encode"):
                    token_ids = tokenizer.encode(text, add_special_tokens=True)
                else:
                    encoded = tokenizer(
                        text,
                        truncation=False,
                        padding=False,
                        add_special_tokens=True,
                    )
                    token_ids = encoded["input_ids"]
            except Exception as exc:
                raise InvalidEmbeddingError(
                    f"Failed to tokenize input text at index {idx}."
                ) from exc

            token_count = len(token_ids)
            if token_count > max_len:
                raise InputTooLongError(
                    f"Input text at index {idx} has {token_count} tokens, which "
                    f"exceeds max_seq_length={max_len} for '{self._model_name}'."
                )

    def _validate_vectors(
        self,
        raw_vectors: Any,
        *,
        expected_count: int | None,
    ) -> np.ndarray:
        """Convert encoder output to float32 NumPy array and validate shape/values."""
        try:
            vectors = np.asarray(raw_vectors, dtype=np.float32)
        except Exception as exc:
            raise InvalidEmbeddingError(
                "Failed to convert model output to a float32 NumPy array."
            ) from exc

        expected_dim = self.embedding_dimension

        if expected_count is None:
            if vectors.ndim == 2 and vectors.shape[0] == 1:
                vectors = vectors[0]
            if vectors.ndim != 1 or vectors.shape[0] != expected_dim:
                raise InvalidEmbeddingError(
                    f"Expected query embedding shape ({expected_dim},), "
                    f"got {vectors.shape}."
                )
        else:
            if vectors.ndim != 2 or vectors.shape != (expected_count, expected_dim):
                raise InvalidEmbeddingError(
                    f"Expected document embeddings shape "
                    f"({expected_count}, {expected_dim}), got {vectors.shape}."
                )

        if not np.isfinite(vectors).all():
            raise InvalidEmbeddingError(
                "Generated embeddings contain NaN or infinite values."
            )

        return vectors

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Generate normalized float32 embeddings for a sequence of document texts."""
        validated_texts = self._validate_texts(texts)
        model = self._get_model()
        self._validate_token_lengths(model, validated_texts)

        try:
            raw_vectors = model.encode_document(
                validated_texts,
                batch_size=self._batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        except InputTooLongError:
            raise
        except Exception as exc:
            raise InvalidEmbeddingError(
                "Failed to encode document texts into embeddings."
            ) from exc

        return self._validate_vectors(
            raw_vectors,
            expected_count=len(validated_texts),
        )

    def embed_query(self, text: str) -> np.ndarray:
        """Generate a normalized float32 embedding for a single search query."""
        if not isinstance(text, str) or not text.strip():
            raise InvalidEmbeddingError(
                "Query text must be a non-empty, non-whitespace string."
            )

        model = self._get_model()
        self._validate_token_lengths(model, [text])

        try:
            raw_vector = model.encode_query(
                text,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        except InputTooLongError:
            raise
        except Exception as exc:
            raise InvalidEmbeddingError(
                "Failed to encode query text into an embedding."
            ) from exc

        return self._validate_vectors(raw_vector, expected_count=None)
