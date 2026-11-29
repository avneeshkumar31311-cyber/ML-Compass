"""Dense vector retrieval service for ML Compass."""

from __future__ import annotations

from src.ml_compass.embeddings.sentence_transformer import SentenceTransformerEmbedder
from src.ml_compass.retrieval.exceptions import InvalidRetrievalRequestError
from src.ml_compass.retrieval.models import RetrievedChunk
from src.ml_compass.vector_store.chroma_store import ChromaVectorStore


class DenseRetriever:
    """Retrieve ranked chunks from ChromaDB using dense query embeddings."""

    def __init__(
        self,
        embedder: SentenceTransformerEmbedder,
        vector_store: ChromaVectorStore,
    ) -> None:
        """Initialize the retriever with injected embedder and vector store.

        Args:
            embedder:     Pre-configured ``SentenceTransformerEmbedder`` instance.
            vector_store: Pre-configured ``ChromaVectorStore`` instance.
        """
        if embedder is None:
            raise InvalidRetrievalRequestError("embedder must not be None.")
        if vector_store is None:
            raise InvalidRetrievalRequestError("vector_store must not be None.")

        self._embedder = embedder
        self._vector_store = vector_store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        source: str | None = None,
        document_id: str | None = None,
    ) -> tuple[RetrievedChunk, ...]:
        """Embed a query and retrieve the top-k matching chunks from ChromaDB.

        Args:
            query:       Non-empty natural-language search query.
            top_k:       Positive integer maximum number of results to return.
            source:      Optional exact source filename to filter results by.
            document_id: Optional exact document ID to filter results by.

        Returns:
            Immutable tuple of ``RetrievedChunk`` objects ordered as returned
            by ChromaDB, or ``()`` when no matches exist.

        Raises:
            InvalidRetrievalRequestError: If ``query``, ``top_k``, ``source``,
                or ``document_id`` fails validation.
        """
        if not isinstance(query, str) or not query.strip():
            raise InvalidRetrievalRequestError(
                "query must be a non-empty, non-whitespace string."
            )

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise InvalidRetrievalRequestError(
                f"top_k must be a positive integer, got {top_k!r}."
            )

        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise InvalidRetrievalRequestError(
                "source must be a non-empty, non-whitespace string when provided."
            )

        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise InvalidRetrievalRequestError(
                "document_id must be a non-empty, non-whitespace string when provided."
            )

        query_vector = self._embedder.embed_query(query)
        if document_id is not None and source is not None:
            where: dict[str, object] | None = {
                "$and": [{"source": source}, {"document_id": document_id}]
            }
        elif document_id is not None:
            where = {"document_id": document_id}
        elif source is not None:
            where = {"source": source}
        else:
            where = None
        search_results = self._vector_store.search(
            query_vector,
            top_k=top_k,
            where=where,
        )

        if not search_results:
            return ()

        retrieved: list[RetrievedChunk] = []
        for rank, result in enumerate(search_results, start=1):
            distance = float(result.distance)
            retrieved.append(
                RetrievedChunk(
                    id=result.id,
                    chunk=result.chunk,
                    rank=rank,
                    distance=distance,
                    similarity_score=1.0 - distance,
                )
            )

        return tuple(retrieved)
