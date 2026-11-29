"""End-to-end RAG integration smoke test script for ML Compass.

Usage (from repository root):
    python -m scripts.run_rag_integration_smoke
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import pymupdf

from src.ml_compass.chunking import chunk_pages
from src.ml_compass.embeddings import SentenceTransformerEmbedder
from src.ml_compass.generation import (
    GeminiAnswerGenerator,
    GroundedAnswer,
    GroundedRAGService,
)
from src.ml_compass.ingestion import extract_pdf_pages
from src.ml_compass.retrieval import DenseRetriever
from src.ml_compass.vector_store import ChromaVectorStore

SYNTHETIC_PDF_FILENAME = "ml_compass_rag_smoke.pdf"
SYNTHETIC_PDF_TEXT = (
    "Gradient Descent is a first-order iterative optimization algorithm used in "
    "machine learning to minimize a differentiable loss function. At each step, "
    "model parameters are updated in the opposite direction of the gradient of "
    "the loss function, scaled by a positive learning rate hyperparameter."
)
GROUNDED_QUESTION = (
    "How does gradient descent update model parameters to minimize loss?"
)
NONEXISTENT_SOURCE = "nonexistent_document.pdf"


def _create_synthetic_pdf(pdf_path: Path) -> Path:
    """Create a temporary one-page PDF containing ML content."""
    document = pymupdf.open()
    try:
        page = document.new_page()
        rect = pymupdf.Rect(50, 50, 545, 750)
        page.insert_textbox(rect, SYNTHETIC_PDF_TEXT, fontsize=12)
        document.save(pdf_path)
    finally:
        document.close()
    return pdf_path


def run_rag_smoke_test(
    *,
    embedder: SentenceTransformerEmbedder | None = None,
    generator: GeminiAnswerGenerator | None = None,
) -> tuple[GroundedAnswer, GroundedAnswer]:
    """Execute the end-to-end PDF -> Chunk -> Embed -> Chroma -> Retrieve -> Gemini flow."""
    active_embedder = embedder or SentenceTransformerEmbedder()
    active_generator = generator or GeminiAnswerGenerator()
    store: ChromaVectorStore | None = None
    service: GroundedRAGService | None = None

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pdf_path = _create_synthetic_pdf(tmp_path / SYNTHETIC_PDF_FILENAME)

            ingestion_result = extract_pdf_pages(pdf_path)
            chunks = chunk_pages(ingestion_result.pages)
            embeddings = active_embedder.embed_documents([chunk.text for chunk in chunks])

            store = ChromaVectorStore(
                persist_directory=tmp_path / "chroma",
                collection_name="ml_compass_rag_smoke",
                embedding_model_name=active_embedder.model_name,
                embedding_dimension=active_embedder.embedding_dimension,
            )
            store.upsert_chunks(chunks, embeddings)
            retriever = DenseRetriever(active_embedder, store)
            service = GroundedRAGService(retriever, active_generator)

            # 1. Live grounded answer check
            grounded_answer = service.answer_question(GROUNDED_QUESTION, top_k=3)
            if grounded_answer.is_abstention:
                raise RuntimeError(
                    "Expected a grounded answer for the synthetic PDF, got abstention."
                )
            if not grounded_answer.citations:
                raise RuntimeError(
                    "Expected at least one verified citation in grounded answer."
                )
            for citation in grounded_answer.citations:
                if (
                    citation.source != SYNTHETIC_PDF_FILENAME
                    or citation.page_number != 1
                    or citation.chunk_index < 1
                ):
                    raise RuntimeError(
                        f"Citation metadata mismatch: {citation!r}"
                    )

            # 2. Insufficient-context abstention check (must not call Gemini)
            abstention_answer = service.answer_question(
                GROUNDED_QUESTION,
                top_k=3,
                source=NONEXISTENT_SOURCE,
            )
            if not abstention_answer.is_abstention:
                raise RuntimeError(
                    "Expected abstention when filtering by a nonexistent source."
                )
            if abstention_answer.citations or abstention_answer.retrieved_chunks:
                raise RuntimeError(
                    "Abstention response unexpectedly included citations or chunks."
                )

            print("ML Compass — End-to-End RAG Integration Smoke Test")
            print(f"Model      : {active_generator.model_name}")
            print(
                f"PDF Source : {SYNTHETIC_PDF_FILENAME} "
                f"(pages={ingestion_result.total_pages}, chunks={len(chunks)})"
            )
            print(f"Answer     : {grounded_answer.answer}")
            print(
                "Citations  : "
                + ", ".join(
                    f"{c.marker} -> {c.source} p.{c.page_number} c.{c.chunk_index}"
                    for c in grounded_answer.citations
                )
            )
            print(
                f"Abstention : is_abstention={abstention_answer.is_abstention}, "
                f"citations={len(abstention_answer.citations)}"
            )
            print("Live Gemini RAG integration succeeded.")

            return grounded_answer, abstention_answer
    finally:
        if service is not None:
            service.close()
        else:
            active_generator.close()
        if store is not None:
            store.close()


def main() -> int:
    """CLI entry point for end-to-end RAG integration smoke verification."""
    try:
        run_rag_smoke_test()
    except Exception as exc:
        print(
            f"End-to-end RAG integration failed ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
