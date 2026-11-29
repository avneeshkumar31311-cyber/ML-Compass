"""Unit tests for SentenceTransformerEmbedder using fake/injected models."""

from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ml_compass.embeddings import (
    EmbeddingError,
    InputTooLongError,
    InvalidEmbeddingError,
    ModelLoadError,
    SentenceTransformerEmbedder,
)
from src.ml_compass.embeddings.sentence_transformer import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MAX_SEQ_LENGTH,
    DEFAULT_MODEL_NAME,
)


class _FakeTokenizer:
    """Deterministic whitespace tokenizer simulating HF tokenizer behavior."""

    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if self._fail:
            raise RuntimeError("tokenizer failure")
        tokens = text.split()
        # Simulate [CLS] + [SEP] when add_special_tokens=True.
        extra = 2 if add_special_tokens else 0
        return list(range(len(tokens) + extra))


class _FakeSentenceTransformer:
    """Fake SentenceTransformer recording calls and returning deterministic vectors."""

    def __init__(
        self,
        *,
        dim: int = 384,
        max_seq_length: int = 512,
        return_nan: bool = False,
        return_inf: bool = False,
        wrong_dim: int | None = None,
        tokenizer_fail: bool = False,
    ) -> None:
        self._dim = dim
        self.max_seq_length = max_seq_length
        self._return_nan = return_nan
        self._return_inf = return_inf
        self._wrong_dim = wrong_dim
        self.tokenizer = _FakeTokenizer(fail=tokenizer_fail)
        self.encode_document_calls: list[dict[str, Any]] = []
        self.encode_query_calls: list[dict[str, Any]] = []

    def get_embedding_dimension(self) -> int:
        return self._dim

    def _make_vector(self, seed: int, dim: int) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        vec[seed % dim] = 1.0
        if dim > 1:
            vec[(seed + 1) % dim] = 0.5
        vec /= np.linalg.norm(vec)
        if self._return_nan:
            vec[0] = np.nan
        if self._return_inf:
            vec[0] = np.inf
        return vec

    def encode_document(
        self,
        texts: list[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        self.encode_document_calls.append(
            {
                "texts": list(texts),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        out_dim = self._wrong_dim if self._wrong_dim is not None else self._dim
        rows = [self._make_vector(i, out_dim) for i in range(len(texts))]
        return np.vstack(rows).astype(np.float32)

    def encode_query(
        self,
        text: str,
        *,
        show_progress_bar: bool,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        self.encode_query_calls.append(
            {
                "text": text,
                "show_progress_bar": show_progress_bar,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        out_dim = self._wrong_dim if self._wrong_dim is not None else self._dim
        return self._make_vector(0, out_dim)


# ---------------------------------------------------------------------------
# Configuration, defaults, and lazy loading
# ---------------------------------------------------------------------------


def test_embedder_defaults_and_properties() -> None:
    """Default configuration exposes expected model_name, dimension, and max_seq_length."""
    embedder = SentenceTransformerEmbedder()
    assert embedder.model_name == DEFAULT_MODEL_NAME
    assert embedder.embedding_dimension == DEFAULT_EMBEDDING_DIMENSION
    assert embedder.max_seq_length == DEFAULT_MAX_SEQ_LENGTH
    assert embedder._model is None  # not loaded on construction


def test_embedder_invalid_constructor_args_raise() -> None:
    """Invalid model_name, device, or batch_size raise InvalidEmbeddingError."""
    with pytest.raises(InvalidEmbeddingError):
        SentenceTransformerEmbedder(model_name="   ")
    with pytest.raises(InvalidEmbeddingError):
        SentenceTransformerEmbedder(device="")
    with pytest.raises(InvalidEmbeddingError):
        SentenceTransformerEmbedder(batch_size=0)
    with pytest.raises(InvalidEmbeddingError):
        SentenceTransformerEmbedder(batch_size=-4)


def test_embedder_lazy_loads_and_reuses_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """SentenceTransformer is loaded only on first call and reused afterward."""
    created_calls: list[tuple[str, str]] = []
    fake_model = _FakeSentenceTransformer()

    def _fake_ctor(model_name: str, device: str = "cpu") -> _FakeSentenceTransformer:
        created_calls.append((model_name, device))
        return fake_model

    fake_module = SimpleNamespace(SentenceTransformer=_fake_ctor)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder(device="cpu", batch_size=16)
    assert created_calls == []

    vec1 = embedder.embed_query("What is gradient descent?")
    assert len(created_calls) == 1
    assert created_calls[0] == (DEFAULT_MODEL_NAME, "cpu")
    assert vec1.shape == (384,)

    docs = embedder.embed_documents(["Gradient descent", "Backpropagation"])
    assert len(created_calls) == 1  # model reused, not reloaded
    assert docs.shape == (2, 384)


def test_embedder_model_load_failure_chains_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Import or instantiation failures raise ModelLoadError with __cause__."""
    def _failing_ctor(model_name: str, device: str = "cpu") -> None:
        raise OSError("network disabled")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_failing_ctor),
    )

    embedder = SentenceTransformerEmbedder()
    with pytest.raises(ModelLoadError, match="Failed to load") as exc_info:
        embedder.embed_query("test query")
    assert isinstance(exc_info.value.__cause__, OSError)


def test_embedder_import_failure_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing/unimportable sentence_transformers raises ModelLoadError."""
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sentence_transformers":
            raise ImportError("no sentence_transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    embedder = SentenceTransformerEmbedder()
    with pytest.raises(ModelLoadError) as exc_info:
        embedder.embed_documents(["hello"])
    assert isinstance(exc_info.value.__cause__, ImportError)


# ---------------------------------------------------------------------------
# Document and query encoding
# ---------------------------------------------------------------------------


def test_embed_documents_shape_dtype_normalization_and_flags() -> None:
    """embed_documents uses encode_document with expected flags and normalized float32 output."""
    fake = _FakeSentenceTransformer(dim=384)
    embedder = SentenceTransformerEmbedder(batch_size=8, model=fake)

    vectors = embedder.embed_documents(["Chunk one", "Chunk two", "Chunk three"])

    assert isinstance(vectors, np.ndarray)
    assert vectors.dtype == np.float32
    assert vectors.shape == (3, 384)
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)

    assert len(fake.encode_document_calls) == 1
    assert len(fake.encode_query_calls) == 0
    call = fake.encode_document_calls[0]
    assert call["batch_size"] == 8
    assert call["show_progress_bar"] is False
    assert call["normalize_embeddings"] is True
    assert call["convert_to_numpy"] is True


def test_embed_query_shape_dtype_normalization_and_flags() -> None:
    """embed_query uses encode_query with expected flags and 1D normalized float32 output."""
    fake = _FakeSentenceTransformer(dim=384)
    embedder = SentenceTransformerEmbedder(model=fake)

    vector = embedder.embed_query("Explain backpropagation")

    assert isinstance(vector, np.ndarray)
    assert vector.dtype == np.float32
    assert vector.shape == (384,)
    np.testing.assert_allclose(np.linalg.norm(vector), 1.0, atol=1e-5)

    assert len(fake.encode_query_calls) == 1
    assert len(fake.encode_document_calls) == 0
    call = fake.encode_query_calls[0]
    assert call["show_progress_bar"] is False
    assert call["normalize_embeddings"] is True
    assert call["convert_to_numpy"] is True


# ---------------------------------------------------------------------------
# Input and vector validation
# ---------------------------------------------------------------------------


def test_embed_documents_rejects_empty_whitespace_and_non_string() -> None:
    """Empty sequences, blank items, and non-string items raise InvalidEmbeddingError."""
    embedder = SentenceTransformerEmbedder(model=_FakeSentenceTransformer())

    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_documents([])
    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_documents("single string")  # type: ignore[arg-type]
    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_documents(["valid", "   "])
    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_documents(["valid", 123])  # type: ignore[list-item]


def test_embed_query_rejects_empty_whitespace_and_non_string() -> None:
    """Empty, whitespace-only, or non-string queries raise InvalidEmbeddingError."""
    embedder = SentenceTransformerEmbedder(model=_FakeSentenceTransformer())

    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_query("")
    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_query("  \n\t ")
    with pytest.raises(InvalidEmbeddingError):
        embedder.embed_query(None)  # type: ignore[arg-type]


def test_embedder_rejects_oversized_inputs_via_tokenizer() -> None:
    """Inputs exceeding max_seq_length raise InputTooLongError without truncation."""
    fake = _FakeSentenceTransformer(max_seq_length=10)
    embedder = SentenceTransformerEmbedder(model=fake)

    # 9 words + 2 special tokens = 11 > 10
    oversized = " ".join(f"w{i}" for i in range(9))

    with pytest.raises(InputTooLongError, match="exceeds max_seq_length=10"):
        embedder.embed_documents([oversized])

    with pytest.raises(InputTooLongError, match="exceeds max_seq_length=10"):
        embedder.embed_query(oversized)


def test_embedder_rejects_invalid_dimension_nan_and_inf() -> None:
    """Mismatched output dimensions, NaN, and Inf vectors raise InvalidEmbeddingError."""
    wrong_dim_embedder = SentenceTransformerEmbedder(
        model=_FakeSentenceTransformer(dim=384, wrong_dim=128)
    )
    with pytest.raises(InvalidEmbeddingError, match="Expected document embeddings shape"):
        wrong_dim_embedder.embed_documents(["hello"])
    with pytest.raises(InvalidEmbeddingError, match="Expected query embedding shape"):
        wrong_dim_embedder.embed_query("hello")

    nan_embedder = SentenceTransformerEmbedder(
        model=_FakeSentenceTransformer(return_nan=True)
    )
    with pytest.raises(InvalidEmbeddingError, match="NaN or infinite"):
        nan_embedder.embed_documents(["hello"])
    with pytest.raises(InvalidEmbeddingError, match="NaN or infinite"):
        nan_embedder.embed_query("hello")

    inf_embedder = SentenceTransformerEmbedder(
        model=_FakeSentenceTransformer(return_inf=True)
    )
    with pytest.raises(InvalidEmbeddingError, match="NaN or infinite"):
        inf_embedder.embed_query("hello")


def test_embeddings_public_exports_and_exception_hierarchy() -> None:
    """Public exports and exception inheritance match specification."""
    assert issubclass(ModelLoadError, EmbeddingError)
    assert issubclass(InputTooLongError, EmbeddingError)
    assert issubclass(InvalidEmbeddingError, EmbeddingError)


def test_embedder_prefers_local_files_only_before_network_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_model tries local_files_only=True first and falls back if unavailable."""
    calls: list[dict[str, Any]] = []
    fake_model = _FakeSentenceTransformer()

    def _local_succeeds(
        model_name: str, device: str = "cpu", **kwargs: Any
    ) -> _FakeSentenceTransformer:
        calls.append({"model_name": model_name, "device": device, **kwargs})
        return fake_model

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_local_succeeds),
    )
    embedder = SentenceTransformerEmbedder()
    embedder.embed_query("test")
    assert calls == [
        {
            "model_name": DEFAULT_MODEL_NAME,
            "device": "cpu",
            "local_files_only": True,
        }
    ]

    # When local_files_only=True fails, falls back to network/default constructor
    fallback_calls: list[dict[str, Any]] = []

    def _local_fails_then_fallback(
        model_name: str, device: str = "cpu", **kwargs: Any
    ) -> _FakeSentenceTransformer:
        fallback_calls.append({"model_name": model_name, "device": device, **kwargs})
        if kwargs.get("local_files_only"):
            raise OSError("not in local cache")
        return fake_model

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_local_fails_then_fallback),
    )
    embedder_fb = SentenceTransformerEmbedder()
    embedder_fb.embed_query("test")
    assert len(fallback_calls) == 2
    assert fallback_calls[0].get("local_files_only") is True
    assert "local_files_only" not in fallback_calls[1]
