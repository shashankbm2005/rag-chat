"""Sentence Transformers embedding wrapper optimized for CPU execution."""

from __future__ import annotations

import numpy as np

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingError(RuntimeError):
    """Raised when the embedding model fails to load or generate vectors."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D numpy array safely to float32 unit vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    # Prevent division by zero for degenerate empty-like vectors
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    normalized = arr / safe_norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


class EmbeddingModel:
    """Wrapper around SentenceTransformer with CPU execution and vector normalization."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, device: str = "cpu") -> None:
        self.model_name = (model_name or DEFAULT_EMBEDDING_MODEL).strip()
        self.device = device
        self._model = self._load_model()

    def _load_model(self):
        """Load the SentenceTransformer model on CPU with clear diagnostics."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "The 'sentence-transformers' package is not installed. "
                "Run 'pip install -r requirements.txt' to install dependencies."
            ) from exc

        try:
            return SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}' on {self.device}. "
                "If this is the first run, ensure an internet connection is available to "
                f"download the model from Hugging Face. Details: {exc}"
            ) from exc

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimensionality."""
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise EmbeddingError("Unable to determine embedding dimension from model.")
        return int(dim)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for a list of documents."""
        if not texts:
            raise EmbeddingError("Cannot generate embeddings for an empty document list.")

        try:
            vectors = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode document texts: {exc}") from exc

        return l2_normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 embedding of shape (1, dim) for a user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Cannot generate an embedding for an empty query.")

        try:
            vector = self._model.encode(
                [cleaned],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode query: {exc}") from exc

        return l2_normalize(vector)
