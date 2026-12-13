"""FAISS CPU vector store using IndexFlatIP for cosine similarity search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.preprocessing import DocumentRecord


class VectorStoreError(RuntimeError):
    """Raised when FAISS vector index construction or search fails."""


@dataclass
class SearchResult:
    """Single retrieved record along with its cosine similarity score and rank."""

    record: DocumentRecord
    score: float
    rank: int


class FaissVectorStore:
    """In-memory FAISS IndexFlatIP store mapping vector IDs back to dataset records."""

    def __init__(self) -> None:
        self._index = None
        self._records: list[DocumentRecord] = []
        self._dimension: int = 0

    @property
    def is_ready(self) -> bool:
        """Return True if the FAISS index has been populated."""
        return self._index is not None and len(self._records) > 0

    @property
    def size(self) -> int:
        """Return the number of indexed document vectors."""
        return len(self._records)

    @property
    def dimension(self) -> int:
        """Return the dimensionality of stored embeddings."""
        return self._dimension

    def build_index(self, embeddings: np.ndarray, records: list[DocumentRecord]) -> None:
        """Build a fresh FAISS IndexFlatIP from normalized document embeddings."""
        try:
            import faiss
        except ImportError as exc:
            raise VectorStoreError(
                "The 'faiss-cpu' package is not installed. "
                "Run 'pip install -r requirements.txt' to install dependencies."
            ) from exc

        if not records:
            raise VectorStoreError("Cannot build FAISS index with zero records.")

        matrix = np.ascontiguousarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise VectorStoreError(
                f"Expected 2D embedding matrix, got shape {matrix.shape}."
            )
        if matrix.shape[0] != len(records):
            raise VectorStoreError(
                f"Embedding count ({matrix.shape[0]}) does not match record count ({len(records)})."
            )

        dimension = int(matrix.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)

        self._index = index
        self._records = list(records)
        self._dimension = dimension

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        """Search the FAISS IndexFlatIP and return top-K matches with similarity scores."""
        if not self.is_ready or self._index is None:
            raise VectorStoreError("FAISS vector index is not built yet.")

        if top_k < 1:
            raise VectorStoreError("top_k must be at least 1.")

        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        if query_vec.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding dimension ({query_vec.shape[1]}) does not match "
                f"index dimension ({self._dimension})."
            )

        k = min(int(top_k), self.size)
        scores, indices = self._index.search(query_vec, k)

        results: list[SearchResult] = []
        for rank, (raw_score, faiss_idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if faiss_idx < 0 or faiss_idx >= len(self._records):
                continue
            # Clamp minor floating-point drift on unit vectors to [-1.0, 1.0]
            clamped_score = float(max(-1.0, min(1.0, float(raw_score))))
            results.append(
                SearchResult(
                    record=self._records[int(faiss_idx)],
                    score=clamped_score,
                    rank=rank,
                )
            )

        return results
