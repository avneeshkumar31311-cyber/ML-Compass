"""ChromaDB persistent vector store implementation for ML Compass."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.embeddings.sentence_transformer import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
)
from src.ml_compass.vector_store.exceptions import (
    CollectionCompatibilityError,
    InvalidVectorError,
    VectorStoreError,
)
from src.ml_compass.vector_store.models import VectorSearchResult

DEFAULT_PERSIST_DIRECTORY = "storage/chroma"
DEFAULT_COLLECTION_NAME = "ml_compass_chunks"


def _build_chunk_id(chunk: TextChunk) -> str:
    """Generate a deterministic unique ID from chunk provenance."""
    return f"{chunk.source}::p{chunk.page_number}::c{chunk.chunk_index}"


class ChromaVectorStore:
    """Persistent ChromaDB wrapper storing TextChunks with external embeddings."""

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model_name: str = DEFAULT_MODEL_NAME,
        embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        *,
        client: Any | None = None,
    ) -> None:
        """Initialize or open a persistent Chroma collection.

        Args:
            persist_directory:    Directory where ChromaDB persists data.
            collection_name:      Name of the Chroma collection.
            embedding_model_name: Identifier of the embedding model used to
                                  produce vectors stored in this collection.
            embedding_dimension:  Expected dimensionality of stored vectors.
            client:               Optional pre-constructed Chroma client for
                                  testing.
        """
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise VectorStoreError("collection_name must be a non-empty string.")
        if (
            not isinstance(embedding_model_name, str)
            or not embedding_model_name.strip()
        ):
            raise VectorStoreError("embedding_model_name must be a non-empty string.")
        if embedding_dimension <= 0:
            raise VectorStoreError(
                f"embedding_dimension must be positive, got {embedding_dimension!r}."
            )

        self._persist_directory = Path(persist_directory)
        self._collection_name = collection_name
        self._embedding_model_name = embedding_model_name
        self._embedding_dimension = embedding_dimension
        self._client = client
        self._collection: Any | None = None
        self._closed = False

        self._initialize_collection()

    def _initialize_collection(self) -> None:
        """Create persistence directory, open client, and validate collection metadata."""
        if self._client is None:
            self._persist_directory.mkdir(parents=True, exist_ok=True)
            try:
                import chromadb
            except Exception as exc:
                raise VectorStoreError(
                    "Failed to import chromadb. Ensure it is installed."
                ) from exc

            try:
                self._client = chromadb.PersistentClient(
                    path=str(self._persist_directory)
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to initialize Chroma PersistentClient at "
                    f"'{self._persist_directory}'."
                ) from exc

        expected_metadata = {
            "hnsw:space": "cosine",
            "embedding_model_name": self._embedding_model_name,
            "embedding_dimension": self._embedding_dimension,
        }

        try:
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata=expected_metadata,
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to open or create Chroma collection '{self._collection_name}'."
            ) from exc

        self._validate_collection_compatibility()

    def _validate_collection_compatibility(self) -> None:
        """Ensure an existing collection matches configured model and dimension."""
        meta = getattr(self._collection, "metadata", None) or {}
        stored_model = meta.get("embedding_model_name")
        stored_dim = meta.get("embedding_dimension")
        stored_space = meta.get("hnsw:space")

        if stored_model is not None and stored_model != self._embedding_model_name:
            raise CollectionCompatibilityError(
                f"Collection '{self._collection_name}' uses embedding model "
                f"'{stored_model}', which is incompatible with configured "
                f"'{self._embedding_model_name}'."
            )

        if stored_dim is not None and int(stored_dim) != self._embedding_dimension:
            raise CollectionCompatibilityError(
                f"Collection '{self._collection_name}' has embedding dimension "
                f"{stored_dim}, which is incompatible with configured "
                f"{self._embedding_dimension}."
            )

        if stored_space is not None and stored_space != "cosine":
            raise CollectionCompatibilityError(
                f"Collection '{self._collection_name}' uses distance space "
                f"'{stored_space}', expected 'cosine'."
            )

    def _ensure_open(self) -> Any:
        """Return the active collection or raise if store has been closed."""
        if self._closed or self._collection is None:
            raise VectorStoreError(
                "Vector store is closed and cannot perform operations."
            )
        return self._collection

    def upsert_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Any,
    ) -> int:
        """Upsert TextChunks and their precomputed embeddings into Chroma.

        Args:
            chunks:     Sequence of ``TextChunk`` objects to store.
            embeddings: 2D array-like of shape ``(len(chunks), embedding_dimension)``.

        Returns:
            Number of chunks processed (``0`` if ``chunks`` is empty).
        """
        collection = self._ensure_open()

        if len(chunks) == 0:
            arr = np.asarray(embeddings)
            if arr.size != 0:
                raise InvalidVectorError(
                    "Received non-empty embeddings for an empty chunk sequence."
                )
            return 0

        try:
            vectors = np.asarray(embeddings, dtype=np.float32)
        except Exception as exc:
            raise InvalidVectorError(
                "Failed to convert embeddings to a float32 NumPy array."
            ) from exc

        if vectors.ndim != 2 or vectors.shape != (
            len(chunks),
            self._embedding_dimension,
        ):
            raise InvalidVectorError(
                f"Expected embeddings shape ({len(chunks)}, "
                f"{self._embedding_dimension}), got {vectors.shape}."
            )

        if not np.isfinite(vectors).all():
            raise InvalidVectorError(
                "Embeddings contain NaN or infinite values."
            )

        ids = [_build_chunk_id(chunk) for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "source": chunk.source,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]

        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors.tolist(),
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert {len(chunks)} chunks into '{self._collection_name}'."
            ) from exc

        return len(chunks)

    def search(
        self,
        query_embedding: Any,
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """Perform dense cosine similarity search using an external query vector."""
        collection = self._ensure_open()

        if top_k <= 0:
            raise VectorStoreError(
                f"top_k must be greater than zero, got {top_k!r}."
            )

        try:
            vector = np.asarray(query_embedding, dtype=np.float32)
        except Exception as exc:
            raise InvalidVectorError(
                "Failed to convert query_embedding to a float32 NumPy array."
            ) from exc

        if vector.ndim != 1 or vector.shape[0] != self._embedding_dimension:
            raise InvalidVectorError(
                f"Expected query_embedding shape ({self._embedding_dimension},), "
                f"got {vector.shape}."
            )

        if not np.isfinite(vector).all():
            raise InvalidVectorError(
                "query_embedding contains NaN or infinite values."
            )

        total_records = self.count()
        if total_records == 0:
            return ()

        n_results = min(top_k, total_records)

        try:
            raw = collection.query(
                query_embeddings=[vector.tolist()],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to query collection '{self._collection_name}'."
            ) from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[VectorSearchResult] = []
        for record_id, doc, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list
        ):
            meta_dict = meta or {}
            chunk = TextChunk(
                text=doc,
                source=str(meta_dict["source"]),
                page_number=int(meta_dict["page_number"]),
                chunk_index=int(meta_dict["chunk_index"]),
            )
            results.append(
                VectorSearchResult(
                    id=str(record_id),
                    chunk=chunk,
                    distance=float(dist),
                )
            )

        return tuple(results)

    def count(self) -> int:
        """Return the number of stored chunks in the collection."""
        collection = self._ensure_open()
        try:
            return int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count records in '{self._collection_name}'."
            ) from exc

    def delete_by_source(self, source: str) -> None:
        """Delete all stored chunks matching the exact source filename."""
        collection = self._ensure_open()
        if not isinstance(source, str) or not source.strip():
            raise VectorStoreError("source must be a non-empty string.")
        try:
            collection.delete(where={"source": source})
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete records for source '{source}'."
            ) from exc

    def close(self) -> None:
        """Safely release client and collection references without deleting data."""
        self._collection = None
        self._client = None
        self._closed = True
