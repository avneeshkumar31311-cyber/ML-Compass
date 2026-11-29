"""Offline end-to-end RAG pipeline integration tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pymupdf
import pytest

from src.ml_compass.chunking import chunk_pages
from src.ml_compass.embeddings import SentenceTransformerEmbedder
from src.ml_compass.generation import GeminiAnswerGenerator, GroundedRAGService
from src.ml_compass.ingestion import extract_pdf_pages
from src.ml_compass.retrieval import DenseRetriever
from src.ml_compass.vector_store import ChromaVectorStore


class _FakeEmbeddingModel:
    """Deterministic offline SentenceTransformer double."""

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


class _FakeGeminiClient:
    """Fake Gemini SDK client tracking generate_content and close calls."""

    def __init__(self, response_text: str) -> None:
        self.closed = False
        self.generate_calls = 0
        self.prompts: list[str] = []

        class _Models:
            def __init__(self, outer: _FakeGeminiClient) -> None:
                self._outer = outer

            def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
                self._outer.generate_calls += 1
                self._outer.prompts.append(contents)
                return SimpleNamespace(text=response_text)

        self.models = _Models(self)

    def close(self) -> None:
        self.closed = True


def test_end_to_end_pdf_to_grounded_answer_and_abstention_without_network(
    tmp_path: Path,
) -> None:
    """Full PDF -> Chunk -> Embed -> Chroma -> Retrieve -> RAGService -> Cleanup test."""
    pdf_path = tmp_path / "gradient_descent_guide.pdf"
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_textbox(
            pymupdf.Rect(50, 50, 545, 750),
            "Gradient Descent updates parameters iteratively in the opposite "
            "direction of the loss gradient.",
            fontsize=12,
        )
        doc.save(pdf_path)
    finally:
        doc.close()

    ingestion = extract_pdf_pages(pdf_path)
    assert ingestion.total_pages == 1
    assert ingestion.source == "gradient_descent_guide.pdf"

    chunks = chunk_pages(ingestion.pages)
    assert len(chunks) == 1
    assert chunks[0].source == "gradient_descent_guide.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 1

    embedder = SentenceTransformerEmbedder(model=_FakeEmbeddingModel(dim=4))
    vectors = embedder.embed_documents([c.text for c in chunks])

    fake_gemini = _FakeGeminiClient(
        "Gradient Descent updates parameters in the opposite direction of the gradient [S1]."
    )
    generator = GeminiAnswerGenerator(
        client=fake_gemini,
        model_name="gemini-3.8-flash",
        load_env=False,
    )

    store = ChromaVectorStore(
        persist_directory=tmp_path / "chroma_store",
        collection_name="test_rag_e2e",
        embedding_model_name=embedder.model_name,
        embedding_dimension=embedder.embedding_dimension,
    )
    service: GroundedRAGService | None = None
    try:
        store.upsert_chunks(chunks, vectors)
        retriever = DenseRetriever(embedder, store)
        service = GroundedRAGService(retriever, generator)

        # Grounded answer path
        answer = service.answer_question("How does gradient descent update parameters?", top_k=3)
        assert answer.is_abstention is False
        assert fake_gemini.generate_calls == 1
        assert "gradient_descent_guide.pdf" in fake_gemini.prompts[0]
        assert len(answer.retrieved_chunks) == 1
        assert len(answer.citations) == 1
        assert answer.citations[0].marker == "[S1]"
        assert answer.citations[0].source == "gradient_descent_guide.pdf"
        assert answer.citations[0].page_number == 1
        assert answer.citations[0].chunk_index == 1

        # Insufficient-context path (must not invoke Gemini)
        abstention = service.answer_question(
            "How does gradient descent update parameters?",
            top_k=3,
            source="missing_doc.pdf",
        )
        assert abstention.is_abstention is True
        assert abstention.citations == ()
        assert abstention.retrieved_chunks == ()
        assert fake_gemini.generate_calls == 1  # unchanged
    finally:
        if service is not None:
            service.close()
        store.close()

    assert fake_gemini.closed is True
    assert store._closed is True


def test_smoke_script_succeeds_and_cleans_up_with_injected_fakes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_rag_smoke_test completes grounded + abstention paths, cleans up, and hides secrets."""
    from scripts import run_rag_integration_smoke as smoke

    embedder = SentenceTransformerEmbedder(model=_FakeEmbeddingModel(dim=4))
    fake_gemini = _FakeGeminiClient(
        "Gradient Descent updates parameters in the opposite direction of the gradient [S1]."
    )
    generator = GeminiAnswerGenerator(
        client=fake_gemini,
        api_key="top-secret-api-key",
        model_name="gemini-3.8-flash",
        load_env=False,
    )

    observed_dirs: list[Path] = []
    store_close_calls = 0
    real_init = ChromaVectorStore.__init__
    real_close = ChromaVectorStore.close

    def _spy_init(self: ChromaVectorStore, *args: Any, **kwargs: Any) -> None:
        observed_dirs.append(Path(kwargs["persist_directory"]))
        real_init(self, *args, **kwargs)

    def _spy_close(self: ChromaVectorStore) -> None:
        nonlocal store_close_calls
        store_close_calls += 1
        real_close(self)

    monkeypatch.setattr(ChromaVectorStore, "__init__", _spy_init)
    monkeypatch.setattr(ChromaVectorStore, "close", _spy_close)

    grounded, abstention = smoke.run_rag_smoke_test(
        embedder=embedder,
        generator=generator,
    )

    assert grounded.is_abstention is False
    assert len(grounded.citations) == 1
    assert grounded.citations[0].source == smoke.SYNTHETIC_PDF_FILENAME
    assert abstention.is_abstention is True
    assert abstention.citations == ()
    assert fake_gemini.generate_calls == 1
    assert fake_gemini.closed is True
    assert store_close_calls == 1
    assert len(observed_dirs) == 1
    assert "storage/chroma" not in str(observed_dirs[0])
    assert not observed_dirs[0].exists()

    output = capsys.readouterr().out
    assert "top-secret-api-key" not in output


def test_smoke_script_closes_generator_when_pdf_extraction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generator is closed if extract_pdf_pages fails."""
    from scripts import run_rag_integration_smoke as smoke

    embedder = SentenceTransformerEmbedder(model=_FakeEmbeddingModel(dim=4))
    fake_gemini = _FakeGeminiClient("unused [S1]")
    generator = GeminiAnswerGenerator(client=fake_gemini, load_env=False)

    def _boom(_: Any) -> None:
        raise RuntimeError("pdf extraction failed")

    monkeypatch.setattr(smoke, "extract_pdf_pages", _boom)

    with pytest.raises(RuntimeError, match="pdf extraction failed"):
        smoke.run_rag_smoke_test(embedder=embedder, generator=generator)

    assert fake_gemini.closed is True


def test_smoke_script_closes_generator_when_embedding_fails() -> None:
    """Generator is closed if embed_documents fails."""
    from scripts import run_rag_integration_smoke as smoke
    from src.ml_compass.embeddings import InvalidEmbeddingError

    class _FailingEmbedModel(_FakeEmbeddingModel):
        def encode_document(self, texts: list[str], **_: Any) -> np.ndarray:
            raise RuntimeError("embedding failure")

    embedder = SentenceTransformerEmbedder(model=_FailingEmbedModel(dim=4))
    fake_gemini = _FakeGeminiClient("unused [S1]")
    generator = GeminiAnswerGenerator(client=fake_gemini, load_env=False)

    with pytest.raises(InvalidEmbeddingError):
        smoke.run_rag_smoke_test(embedder=embedder, generator=generator)

    assert fake_gemini.closed is True


def test_smoke_script_closes_resources_when_store_init_or_upsert_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generator (and store if created) are closed on ChromaVectorStore init/upsert failure."""
    from scripts import run_rag_integration_smoke as smoke

    embedder = SentenceTransformerEmbedder(model=_FakeEmbeddingModel(dim=4))

    # Case 1: store init fails
    fake_gemini_1 = _FakeGeminiClient("unused [S1]")
    gen_1 = GeminiAnswerGenerator(client=fake_gemini_1, load_env=False)

    def _fail_init(self: ChromaVectorStore, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("chroma init failed")

    monkeypatch.setattr(ChromaVectorStore, "__init__", _fail_init)
    with pytest.raises(RuntimeError, match="chroma init failed"):
        smoke.run_rag_smoke_test(embedder=embedder, generator=gen_1)
    assert fake_gemini_1.closed is True

    # Case 2: store init succeeds, upsert_chunks fails
    monkeypatch.undo()
    fake_gemini_2 = _FakeGeminiClient("unused [S1]")
    gen_2 = GeminiAnswerGenerator(client=fake_gemini_2, load_env=False)
    store_close_calls = 0
    real_close = ChromaVectorStore.close

    def _spy_close(self: ChromaVectorStore) -> None:
        nonlocal store_close_calls
        store_close_calls += 1
        real_close(self)

    def _fail_upsert(self: ChromaVectorStore, *args: Any, **kwargs: Any) -> int:
        raise RuntimeError("upsert failed")

    monkeypatch.setattr(ChromaVectorStore, "close", _spy_close)
    monkeypatch.setattr(ChromaVectorStore, "upsert_chunks", _fail_upsert)
    with pytest.raises(RuntimeError, match="upsert failed"):
        smoke.run_rag_smoke_test(embedder=embedder, generator=gen_2)
    assert fake_gemini_2.closed is True
    assert store_close_calls == 1


def test_smoke_script_closes_store_and_generator_when_gemini_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both store and generator are closed when Gemini API call fails mid-run."""
    from scripts import run_rag_integration_smoke as smoke
    from src.ml_compass.generation import LLMGenerationError

    embedder = SentenceTransformerEmbedder(model=_FakeEmbeddingModel(dim=4))

    class _FailingGeminiClient(_FakeGeminiClient):
        def __init__(self) -> None:
            super().__init__("unused")

            class _FailModels:
                def generate_content(self, **_: Any) -> Any:
                    raise RuntimeError("503 service unavailable")

            self.models = _FailModels()  # type: ignore[assignment]

    failing_gemini = _FailingGeminiClient()
    generator = GeminiAnswerGenerator(client=failing_gemini, load_env=False)

    store_close_calls = 0
    real_close = ChromaVectorStore.close

    def _spy_close(self: ChromaVectorStore) -> None:
        nonlocal store_close_calls
        store_close_calls += 1
        real_close(self)

    monkeypatch.setattr(ChromaVectorStore, "close", _spy_close)

    with pytest.raises(LLMGenerationError):
        smoke.run_rag_smoke_test(embedder=embedder, generator=generator)

    assert failing_gemini.closed is True
    assert store_close_calls == 1
