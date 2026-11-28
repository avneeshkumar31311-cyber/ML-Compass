"""Automated QA tests for the retrieval benchmark dataset and runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import run_retrieval_benchmark as runner
from scripts.run_retrieval_benchmark import (
    BenchmarkValidationError,
    DEFAULT_BENCHMARK_PATH,
    load_and_validate_benchmark,
    main,
    run_benchmark,
)
from src.ml_compass.embeddings import SentenceTransformerEmbedder
from src.ml_compass.vector_store import ChromaVectorStore


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _minimal_valid_payload() -> dict[str, Any]:
    return {
        "chunks": [
            {
                "source": "ml.pdf",
                "page_number": 1,
                "chunk_index": 1,
                "text": "Gradient descent minimizes loss.",
            },
            {
                "source": "ml.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "text": "Backpropagation computes gradients.",
            },
        ],
        "queries": [
            {
                "query_id": "q-1",
                "query": "How does gradient descent work?",
                "relevant_chunk_ids": ["ml.pdf::p1::c1"],
                "relevance_rationale": "Targets gradient descent chunk.",
            }
        ],
    }


# ---------------------------------------------------------------------------
# Dataset & loader validation tests
# ---------------------------------------------------------------------------


def test_real_benchmark_dataset_loads_28_chunks_and_12_queries() -> None:
    """The repository benchmark dataset loads 28 chunks, 12 queries, and valid IDs."""
    chunks, queries, rationales = load_and_validate_benchmark(DEFAULT_BENCHMARK_PATH)

    assert len(chunks) == 28
    assert len(queries) == 12
    assert len(rationales) == 12

    corpus_ids = {f"{c.source}::p{c.page_number}::c{c.chunk_index}" for c in chunks}
    assert len(corpus_ids) == 28
    for eq in queries:
        assert eq.relevant_chunk_ids
        assert eq.relevant_chunk_ids.issubset(corpus_ids)


def test_loader_rejects_missing_file_and_malformed_json(tmp_path: Path) -> None:
    """Missing file and malformed JSON raise BenchmarkValidationError."""
    with pytest.raises(BenchmarkValidationError, match="not found"):
        load_and_validate_benchmark(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="Invalid JSON") as exc_info:
        load_and_validate_benchmark(bad_json)
    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


def test_loader_rejects_invalid_root_and_missing_or_empty_sections(tmp_path: Path) -> None:
    """Non-dict root or missing/empty chunks or queries raise BenchmarkValidationError."""
    with pytest.raises(BenchmarkValidationError, match="root must be an object"):
        load_and_validate_benchmark(_write_json(tmp_path / "list.json", []))

    with pytest.raises(BenchmarkValidationError, match="'chunks'"):
        load_and_validate_benchmark(_write_json(tmp_path / "no_chunks.json", {"chunks": [], "queries": [{}]}))

    payload = _minimal_valid_payload()
    payload["queries"] = []
    with pytest.raises(BenchmarkValidationError, match="'queries'"):
        load_and_validate_benchmark(_write_json(tmp_path / "no_queries.json", payload))


def test_loader_rejects_invalid_and_duplicate_chunks(tmp_path: Path) -> None:
    """Invalid chunk records and duplicate deterministic chunk IDs are rejected."""
    bad_chunk = _minimal_valid_payload()
    bad_chunk["chunks"][0]["page_number"] = 0
    with pytest.raises(BenchmarkValidationError, match="Invalid chunk record"):
        load_and_validate_benchmark(_write_json(tmp_path / "bad_chunk.json", bad_chunk))

    dup_chunk = _minimal_valid_payload()
    dup_chunk["chunks"][1] = dict(dup_chunk["chunks"][0])
    with pytest.raises(BenchmarkValidationError, match="Duplicate chunk ID"):
        load_and_validate_benchmark(_write_json(tmp_path / "dup_chunk.json", dup_chunk))


def test_loader_rejects_invalid_queries_duplicates_missing_ids_and_blank_rationales(
    tmp_path: Path,
) -> None:
    """Invalid queries, duplicate query IDs, missing relevant IDs, empty lists, and blank rationales fail."""
    # Missing relevant chunk ID in corpus
    missing_rel = _minimal_valid_payload()
    missing_rel["queries"][0]["relevant_chunk_ids"] = ["nonexistent.pdf::p1::c1"]
    with pytest.raises(BenchmarkValidationError, match="missing chunk ID"):
        load_and_validate_benchmark(_write_json(tmp_path / "missing_rel.json", missing_rel))

    # Empty relevant_chunk_ids list
    empty_rel = _minimal_valid_payload()
    empty_rel["queries"][0]["relevant_chunk_ids"] = []
    with pytest.raises(BenchmarkValidationError, match="relevant_chunk_ids"):
        load_and_validate_benchmark(_write_json(tmp_path / "empty_rel.json", empty_rel))

    # Blank rationale
    blank_rat = _minimal_valid_payload()
    blank_rat["queries"][0]["relevance_rationale"] = "   "
    with pytest.raises(BenchmarkValidationError, match="relevance_rationale"):
        load_and_validate_benchmark(_write_json(tmp_path / "blank_rat.json", blank_rat))

    # Duplicate query_id
    dup_q = _minimal_valid_payload()
    dup_q["queries"].append(dict(dup_q["queries"][0]))
    with pytest.raises(BenchmarkValidationError, match="Duplicate query_id"):
        load_and_validate_benchmark(_write_json(tmp_path / "dup_q.json", dup_q))

    # Blank query text
    blank_q = _minimal_valid_payload()
    blank_q["queries"][0]["query"] = "  "
    with pytest.raises(BenchmarkValidationError, match="Invalid query record"):
        load_and_validate_benchmark(_write_json(tmp_path / "blank_q.json", blank_q))


@pytest.mark.parametrize("bad_rel_id", [123, None, "", "   ", ["nested"], {"unhashable": 1}])
def test_loader_rejects_non_string_blank_and_unhashable_relevant_ids(
    tmp_path: Path,
    bad_rel_id: object,
) -> None:
    """Non-string, blank, and unhashable relevant_chunk_ids raise BenchmarkValidationError."""
    payload = _minimal_valid_payload()
    payload["queries"][0]["relevant_chunk_ids"] = [bad_rel_id]
    with pytest.raises(BenchmarkValidationError):
        load_and_validate_benchmark(_write_json(tmp_path / "bad_rel_id.json", payload))


def test_loader_rejects_duplicate_ids_inside_single_relevant_list(tmp_path: Path) -> None:
    """Duplicate chunk IDs within one query's relevant_chunk_ids list are rejected."""
    payload = _minimal_valid_payload()
    payload["queries"][0]["relevant_chunk_ids"] = [
        "ml.pdf::p1::c1",
        "ml.pdf::p1::c1",
    ]
    with pytest.raises(BenchmarkValidationError, match="Duplicate"):
        load_and_validate_benchmark(_write_json(tmp_path / "dup_rel.json", payload))


# ---------------------------------------------------------------------------
# Benchmark runner tests (mocked/fake embedder, temporary ChromaDB)
# ---------------------------------------------------------------------------


class _FakeModel:
    """Deterministic offline fake SentenceTransformer for runner tests."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.max_seq_length = 128
        self.tokenizer = self

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

    def encode_document(self, texts: list[str], **_: Any) -> np.ndarray:
        rows = []
        for idx, _ in enumerate(texts):
            vec = np.zeros(self._dim, dtype=np.float32)
            vec[idx % self._dim] = 1.0
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)

    def encode_query(self, text: str, **_: Any) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        vec[0] = 1.0
        return vec


def test_run_benchmark_evaluates_k3_and_k5_in_temp_dir_and_closes_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_benchmark uses a temp ChromaDB, evaluates K=3 and K=5, and closes the store."""
    benchmark_file = _write_json(tmp_path / "bench.json", _minimal_valid_payload())
    fake_embedder = SentenceTransformerEmbedder(model=_FakeModel(dim=4))

    observed_persist_dirs: list[Path] = []
    close_calls = 0
    real_init = ChromaVectorStore.__init__
    real_close = ChromaVectorStore.close

    def _spy_init(self: ChromaVectorStore, *args: Any, **kwargs: Any) -> None:
        observed_persist_dirs.append(Path(kwargs["persist_directory"]))
        real_init(self, *args, **kwargs)

    def _spy_close(self: ChromaVectorStore) -> None:
        nonlocal close_calls
        close_calls += 1
        real_close(self)

    monkeypatch.setattr(runner, "SentenceTransformerEmbedder", lambda: fake_embedder)
    monkeypatch.setattr(ChromaVectorStore, "__init__", _spy_init)
    monkeypatch.setattr(ChromaVectorStore, "close", _spy_close)

    reports = run_benchmark(benchmark_file)

    assert set(reports.keys()) == {3, 5}
    assert reports[3].query_count == 1
    assert reports[5].query_count == 1
    assert close_calls == 1
    assert len(observed_persist_dirs) == 1
    assert "storage/chroma" not in str(observed_persist_dirs[0])
    assert not observed_persist_dirs[0].exists()


def test_run_benchmark_closes_store_when_evaluation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ChromaVectorStore.close() is still called if evaluation raises mid-run."""
    benchmark_file = _write_json(tmp_path / "bench.json", _minimal_valid_payload())
    fake_embedder = SentenceTransformerEmbedder(model=_FakeModel(dim=4))

    close_calls = 0
    real_close = ChromaVectorStore.close

    def _spy_close(self: ChromaVectorStore) -> None:
        nonlocal close_calls
        close_calls += 1
        real_close(self)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("simulated evaluation failure")

    monkeypatch.setattr(runner, "SentenceTransformerEmbedder", lambda: fake_embedder)
    monkeypatch.setattr(ChromaVectorStore, "close", _spy_close)
    monkeypatch.setattr(runner.RetrievalEvaluator, "evaluate", _boom)

    with pytest.raises(RuntimeError, match="simulated evaluation failure"):
        run_benchmark(benchmark_file)

    assert close_calls == 1


def test_main_returns_nonzero_on_validation_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() returns exit code 1 when benchmark validation fails."""
    monkeypatch.setattr(runner, "DEFAULT_BENCHMARK_PATH", tmp_path / "missing.json")
    assert main() == 1
