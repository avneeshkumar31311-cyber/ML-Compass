"""Runnable retrieval benchmark script for ML Compass.

Usage (from repository root):
    python -m scripts.run_retrieval_benchmark
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.embeddings import SentenceTransformerEmbedder
from src.ml_compass.evaluation import (
    EvaluationQuery,
    RetrievalEvaluationReport,
    RetrievalEvaluator,
)
from src.ml_compass.retrieval import DenseRetriever
from src.ml_compass.vector_store import ChromaVectorStore

DEFAULT_BENCHMARK_PATH = Path("data/evaluation/retrieval_benchmark.json")
EVAL_CUTOFFS = (3, 5)


class BenchmarkValidationError(ValueError):
    """Raised when the retrieval benchmark JSON fails schema or integrity checks."""


def _build_chunk_id(chunk: TextChunk) -> str:
    """Deterministic chunk ID matching ChromaVectorStore convention."""
    return f"{chunk.source}::p{chunk.page_number}::c{chunk.chunk_index}"


def load_and_validate_benchmark(
    benchmark_path: Path,
) -> tuple[tuple[TextChunk, ...], tuple[EvaluationQuery, ...], dict[str, str]]:
    """Load and strictly validate the benchmark dataset JSON."""
    if not benchmark_path.exists():
        raise BenchmarkValidationError(
            f"Benchmark file not found: '{benchmark_path}'."
        )

    try:
        raw_text = benchmark_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise BenchmarkValidationError(
            f"Invalid JSON in benchmark file '{benchmark_path}': {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise BenchmarkValidationError("Benchmark JSON root must be an object.")

    raw_chunks = payload.get("chunks")
    raw_queries = payload.get("queries")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise BenchmarkValidationError("Benchmark 'chunks' must be a non-empty list.")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise BenchmarkValidationError("Benchmark 'queries' must be a non-empty list.")

    chunks: list[TextChunk] = []
    corpus_ids: set[str] = set()
    for idx, item in enumerate(raw_chunks):
        if not isinstance(item, dict):
            raise BenchmarkValidationError(f"chunks[{idx}] must be an object.")
        try:
            chunk = TextChunk(
                text=item["text"],
                source=item["source"],
                page_number=item["page_number"],
                chunk_index=item["chunk_index"],
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise BenchmarkValidationError(
                f"Invalid chunk record at chunks[{idx}]: {exc}"
            ) from exc

        chunk_id = _build_chunk_id(chunk)
        if chunk_id in corpus_ids:
            raise BenchmarkValidationError(
                f"Duplicate chunk ID '{chunk_id}' at chunks[{idx}]."
            )
        corpus_ids.add(chunk_id)
        chunks.append(chunk)

    queries: list[EvaluationQuery] = []
    rationales: dict[str, str] = {}
    seen_query_ids: set[str] = set()
    for idx, item in enumerate(raw_queries):
        if not isinstance(item, dict):
            raise BenchmarkValidationError(f"queries[{idx}] must be an object.")

        rationale = item.get("relevance_rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise BenchmarkValidationError(
                f"queries[{idx}].relevance_rationale must be a non-empty string."
            )

        raw_rel = item.get("relevant_chunk_ids")
        if not isinstance(raw_rel, list) or not raw_rel:
            raise BenchmarkValidationError(
                f"queries[{idx}].relevant_chunk_ids must be a non-empty list."
            )

        seen_rel_ids: set[str] = set()
        for rel_idx, cid in enumerate(raw_rel):
            if not isinstance(cid, str) or not cid.strip():
                raise BenchmarkValidationError(
                    f"queries[{idx}].relevant_chunk_ids[{rel_idx}] must be a "
                    f"non-empty string, got {cid!r}."
                )
            if cid in seen_rel_ids:
                raise BenchmarkValidationError(
                    f"Duplicate relevant_chunk_id '{cid}' in queries[{idx}]."
                )
            if cid not in corpus_ids:
                raise BenchmarkValidationError(
                    f"queries[{idx}] references missing chunk ID '{cid}'."
                )
            seen_rel_ids.add(cid)

        try:
            eq = EvaluationQuery(
                query_id=item["query_id"],
                query=item["query"],
                relevant_chunk_ids=frozenset(raw_rel),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise BenchmarkValidationError(
                f"Invalid query record at queries[{idx}]: {exc}"
            ) from exc

        if eq.query_id in seen_query_ids:
            raise BenchmarkValidationError(
                f"Duplicate query_id '{eq.query_id}' at queries[{idx}]."
            )
        seen_query_ids.add(eq.query_id)
        rationales[eq.query_id] = rationale.strip()
        queries.append(eq)

    return tuple(chunks), tuple(queries), rationales


def _print_report(report: RetrievalEvaluationReport) -> None:
    """Print aggregate and per-query benchmark metrics to stdout."""
    print(f"\n=== Retrieval Evaluation (K={report.k}) ===")
    print(f"Queries evaluated : {report.query_count}")
    print(f"Precision@{report.k}       : {report.mean_metrics.precision_at_k:.4f}")
    print(f"Recall@{report.k}          : {report.mean_metrics.recall_at_k:.4f}")
    print(f"MRR@{report.k}             : {report.mean_metrics.reciprocal_rank_at_k:.4f}")
    print(f"Hit Rate@{report.k}        : {report.mean_metrics.hit_rate_at_k:.4f}")
    print("\nPer-query breakdown:")
    for res in report.query_results:
        m = res.metrics
        top_ids = [hit.id for hit in res.retrieved]
        print(
            f"  [{res.query_id}] P@{report.k}={m.precision_at_k:.4f} "
            f"R@{report.k}={m.recall_at_k:.4f} "
            f"MRR@{report.k}={m.reciprocal_rank_at_k:.4f} "
            f"Hit@{report.k}={m.hit_rate_at_k:.4f} | top={top_ids}"
        )


def run_benchmark(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
) -> dict[int, RetrievalEvaluationReport]:
    """Execute the controlled ML retrieval benchmark in a temporary ChromaDB."""
    chunks, queries, _ = load_and_validate_benchmark(benchmark_path)
    embedder = SentenceTransformerEmbedder()
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])

    reports: dict[int, RetrievalEvaluationReport] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ChromaVectorStore(
            persist_directory=Path(tmpdir) / "chroma",
            collection_name="ml_compass_benchmark",
            embedding_model_name=embedder.model_name,
            embedding_dimension=embedder.embedding_dimension,
        )
        try:
            store.upsert_chunks(chunks, embeddings)
            retriever = DenseRetriever(embedder, store)
            evaluator = RetrievalEvaluator(retriever)

            print("ML Compass — Controlled Development Retrieval Benchmark")
            print(f"Model   : {embedder.model_name} (dim={embedder.embedding_dimension})")
            print(f"Corpus  : {len(chunks)} synthetic ML chunks")
            print("Note    : Cosine similarity is not a calibrated probability.")

            for k in EVAL_CUTOFFS:
                report = evaluator.evaluate(queries, k=k)
                reports[k] = report
                _print_report(report)
        finally:
            store.close()

    return reports


def main() -> int:
    """CLI entry point for running the retrieval benchmark."""
    try:
        run_benchmark(DEFAULT_BENCHMARK_PATH)
    except BenchmarkValidationError as exc:
        print(f"Benchmark validation error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Benchmark execution failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
