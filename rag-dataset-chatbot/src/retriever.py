"""Semantic retrieval pipeline with configurable similarity threshold gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from src.embeddings import EmbeddingModel
from src.vector_store import FaissVectorStore, SearchResult

FALLBACK_RESPONSE = "I could not find this information in the provided dataset."


@dataclass
class RetrievalResult:
    """Outcome of semantic retrieval against the FAISS index."""

    query: str
    top_k: int
    threshold: float
    all_candidates: list[SearchResult] = field(default_factory=list)
    matched_records: list[SearchResult] = field(default_factory=list)
    best_score: float = 0.0
    has_sufficient_context: bool = False
    context_text: str = ""


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved records as untrusted structured context for the LLM."""
    if not results:
        return ""

    blocks: list[str] = []
    for item in results:
        rec = item.record
        blocks.append(
            "\n".join(
                [
                    f"[Record ID: {rec.row_id} | Original Row: {rec.original_row_number} | "
                    f"Source: {rec.source} | Similarity: {item.score:.4f}]",
                    rec.searchable_text,
                ]
            )
        )
    return "\n\n---\n\n".join(blocks)


class DatasetRetriever:
    """Coordinates query embedding, FAISS search, and threshold filtering."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FaissVectorStore,
        default_top_k: int = 3,
        default_threshold: float = 0.35,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.default_top_k = max(1, int(default_top_k))
        self.default_threshold = float(default_threshold)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant dataset records if similarity meets the threshold."""
        effective_k = max(1, int(top_k if top_k is not None else self.default_top_k))
        effective_threshold = float(
            threshold if threshold is not None else self.default_threshold
        )

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RetrievalResult(
                query="",
                top_k=effective_k,
                threshold=effective_threshold,
            )

        query_vec = self.embedding_model.embed_query(cleaned_query)
        candidates = self.vector_store.search(query_vec, top_k=effective_k)
        best_score = candidates[0].score if candidates else 0.0

        matched = [item for item in candidates if item.score >= effective_threshold]
        has_context = len(matched) > 0
        context_text = format_context(matched) if has_context else ""

        return RetrievalResult(
            query=cleaned_query,
            top_k=effective_k,
            threshold=effective_threshold,
            all_candidates=candidates,
            matched_records=matched,
            best_score=best_score,
            has_sufficient_context=has_context,
            context_text=context_text,
        )


def evaluate_threshold_candidates(
    retriever: DatasetRetriever,
    calibration_cases: Iterable[tuple[str, bool]],
    candidate_thresholds: Iterable[float] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    top_k: int = 3,
) -> dict[str, object]:
    """Evaluate retrieval accuracy across thresholds using labeled (query, should_match) pairs."""
    scored_cases: list[tuple[str, bool, float]] = []
    for query, should_match in calibration_cases:
        res = retriever.retrieve(query, top_k=top_k, threshold=0.0)
        scored_cases.append((query, should_match, res.best_score))

    threshold_metrics: list[dict[str, float | int]] = []
    best_threshold = retriever.default_threshold
    best_accuracy = -1.0

    for thresh in candidate_thresholds:
        correct = 0
        for _, should_match, score in scored_cases:
            predicted_match = score >= thresh
            if predicted_match == should_match:
                correct += 1
        accuracy = correct / len(scored_cases) if scored_cases else 0.0
        threshold_metrics.append(
            {
                "threshold": round(float(thresh), 3),
                "correct": correct,
                "total": len(scored_cases),
                "accuracy": round(accuracy, 4),
            }
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(thresh)

    return {
        "recommended_threshold": best_threshold,
        "best_accuracy": round(best_accuracy, 4),
        "scored_cases": scored_cases,
        "metrics": threshold_metrics,
    }
