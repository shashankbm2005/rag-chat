"""End-to-end RAG Dataset Chatbot orchestrator and evaluation helpers."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from src.data_loader import FileSource, LoadedDataset, load_dataset
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.llm import GroqAnswerGenerator, LLMStatus
from src.preprocessing import DocumentRecord, PreprocessingSummary, preprocess_dataset
from src.retriever import (
    DatasetRetriever,
    FALLBACK_RESPONSE,
    RetrievalResult,
    evaluate_threshold_candidates,
)
from src.vector_store import FaissVectorStore

MEANINGFUL_CHAR_PATTERN = re.compile(r"[A-Za-z0-9]")


@dataclass
class Citation:
    """Source citation pointing back to an original dataset record."""

    row_id: str
    original_row_number: int
    source: str
    score: float


@dataclass
class ChatAnswer:
    """Complete structured response returned by DatasetChatbot.ask()."""

    question: str
    answer: str
    used_llm: bool
    fallback_triggered: bool
    retrieval_only_mode: bool
    model: str = ""
    error_message: str | None = None
    retrieval: RetrievalResult | None = None
    citations: list[Citation] = field(default_factory=list)


DEFAULT_BENCHMARK_CASES: list[dict[str, object]] = [
    {"question": "Where is AIT located?", "expected_in_dataset": True, "expected_id": "AIT002"},
    {"question": "What is the KCET college code for AIT?", "expected_in_dataset": True, "expected_id": "AIT022"},
    {"question": "Which engineering branches are offered at AIT?", "expected_in_dataset": True, "expected_id": "AIT008"},
    {"question": "What are the placement statistics at AIT?", "expected_in_dataset": True, "expected_id": "AIT011"},
    {"question": "Can students get financial aid or scholarship support at AIT?", "expected_in_dataset": True, "expected_id": "AIT007"},
    {"question": "Does AIT provide student hostel accommodation?", "expected_in_dataset": True, "expected_id": "AIT013"},
    {"question": "What are the course fees at AIT?", "expected_in_dataset": True, "expected_id": "AIT006"},
    {"question": "Is the CSE programme NBA accredited?", "expected_in_dataset": True, "expected_id": "AIT021"},
    {"question": "What is the dress code for the annual convocation ceremony?", "expected_in_dataset": False, "expected_id": None},
    {"question": "Who won the 2022 FIFA World Cup in Qatar?", "expected_in_dataset": False, "expected_id": None},
]


class DatasetChatbot:
    """Manages dataset indexing, vector retrieval, fallback gating, and Groq LLM answers."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        llm_generator: GroqAnswerGenerator | None = None,
        default_top_k: int = 3,
        default_threshold: float = 0.35,
    ) -> None:
        self.embedding_model = embedding_model or EmbeddingModel(
            model_name=embedding_model_name,
            device="cpu",
        )
        self.vector_store = FaissVectorStore()
        self.retriever = DatasetRetriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            default_top_k=default_top_k,
            default_threshold=default_threshold,
        )
        self.llm = llm_generator or GroqAnswerGenerator()

        self.loaded_dataset: LoadedDataset | None = None
        self.records: list[DocumentRecord] = []
        self.summary: PreprocessingSummary | None = None

    @property
    def is_indexed(self) -> bool:
        """Return True when a dataset has been processed and indexed in FAISS."""
        return self.vector_store.is_ready and len(self.records) > 0

    def get_llm_status(self) -> LLMStatus:
        """Return non-sensitive Groq API status."""
        return self.llm.get_status()

    def load_and_index(
        self,
        file_source: FileSource,
        filename: str | None = None,
        required_columns: Sequence[str] | None = None,
    ) -> PreprocessingSummary:
        """Load, preprocess, embed once, and index a CSV or JSON dataset."""
        loaded = load_dataset(
            file_source=file_source,
            filename=filename,
            required_columns=required_columns,
        )
        records, summary = preprocess_dataset(loaded)
        texts = [rec.searchable_text for rec in records]
        embeddings = self.embedding_model.embed_documents(texts)

        self.vector_store.build_index(embeddings=embeddings, records=records)
        self.loaded_dataset = loaded
        self.records = records
        self.summary = summary
        return summary

    @staticmethod
    def is_valid_question(question: str | None) -> bool:
        """Check whether user input is non-empty and contains alphanumeric content."""
        if not isinstance(question, str):
            return False
        stripped = question.strip()
        if len(stripped) < 2:
            return False
        return bool(MEANINGFUL_CHAR_PATTERN.search(stripped))

    def ask(
        self,
        question: str | None,
        top_k: int | None = None,
        threshold: float | None = None,
        model_name: str | None = None,
    ) -> ChatAnswer:
        """Answer a user question strictly using the indexed dataset."""
        if not self.is_indexed:
            raise RuntimeError("No dataset is currently indexed. Load a dataset first.")

        if model_name:
            self.llm.set_model(model_name)

        if not self.is_valid_question(question):
            return ChatAnswer(
                question=str(question or ""),
                answer=FALLBACK_RESPONSE,
                used_llm=False,
                fallback_triggered=True,
                retrieval_only_mode=False,
                model=self.llm.model,
                error_message="Please enter a valid non-empty question.",
                retrieval=None,
                citations=[],
            )

        cleaned_question = question.strip()
        retrieval = self.retriever.retrieve(
            query=cleaned_question,
            top_k=top_k,
            threshold=threshold,
        )

        # Hallucination gate: do NOT call Groq if retrieval similarity is below threshold
        if not retrieval.has_sufficient_context:
            return ChatAnswer(
                question=cleaned_question,
                answer=FALLBACK_RESPONSE,
                used_llm=False,
                fallback_triggered=True,
                retrieval_only_mode=False,
                model=self.llm.model,
                retrieval=retrieval,
                citations=[],
            )

        citations = [
            Citation(
                row_id=match.record.row_id,
                original_row_number=match.record.original_row_number,
                source=match.record.source,
                score=match.score,
            )
            for match in retrieval.matched_records
        ]

        llm_response = self.llm.generate_answer(
            question=cleaned_question,
            context_text=retrieval.context_text,
        )

        # If Groq is unconfigured or failed, never pretend an LLM answer was generated
        if not llm_response.used_llm:
            top_match = retrieval.matched_records[0]
            retrieval_summary = (
                f"LLM generation unavailable ({llm_response.error_message})\n\n"
                f"**Retrieval-Only Mode — Top Matching Record "
                f"({top_match.record.row_id}, Similarity: {top_match.score:.3f}):**\n"
                f"{top_match.record.searchable_text}"
            )
            return ChatAnswer(
                question=cleaned_question,
                answer=retrieval_summary,
                used_llm=False,
                fallback_triggered=False,
                retrieval_only_mode=True,
                model=llm_response.model,
                error_message=llm_response.error_message,
                retrieval=retrieval,
                citations=citations,
            )

        final_text = llm_response.text.strip() or FALLBACK_RESPONSE
        return ChatAnswer(
            question=cleaned_question,
            answer=final_text,
            used_llm=True,
            fallback_triggered=(final_text == FALLBACK_RESPONSE),
            retrieval_only_mode=False,
            model=llm_response.model,
            retrieval=retrieval,
            citations=[] if final_text == FALLBACK_RESPONSE else citations,
        )

    def evaluate(
        self,
        benchmark_cases: Iterable[dict[str, object]] | None = None,
        top_k: int = 3,
        threshold: float = 0.35,
        include_llm: bool = False,
        model_name: str | None = None,
    ) -> dict[str, object]:
        """Run a retrieval accuracy and grounding evaluation benchmark."""
        if not self.is_indexed:
            raise RuntimeError("No dataset is currently indexed. Load a dataset first.")

        cases = list(benchmark_cases or DEFAULT_BENCHMARK_CASES)
        rows: list[dict[str, object]] = []
        in_dataset_scores: list[float] = []
        out_dataset_scores: list[float] = []
        retrieval_correct = 0
        id_hits = 0
        id_total = 0

        for idx, case in enumerate(cases, start=1):
            question = str(case["question"])
            expected_in_dataset = bool(case.get("expected_in_dataset", True))
            expected_id = case.get("expected_id")

            t0 = time.perf_counter()
            if include_llm:
                ans = self.ask(
                    question,
                    top_k=top_k,
                    threshold=threshold,
                    model_name=model_name,
                )
                retrieval = ans.retrieval
                answer_preview = ans.answer
                used_llm = ans.used_llm
                fallback_triggered = ans.fallback_triggered
            else:
                retrieval = self.retriever.retrieve(
                    question,
                    top_k=top_k,
                    threshold=threshold,
                )
                answer_preview = (
                    FALLBACK_RESPONSE
                    if not retrieval.has_sufficient_context
                    else f"Matched {retrieval.matched_records[0].record.row_id}"
                )
                used_llm = False
                fallback_triggered = not retrieval.has_sufficient_context
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            best_score = retrieval.best_score if retrieval else 0.0
            matched_ids = (
                [m.record.row_id for m in retrieval.matched_records] if retrieval else []
            )
            predicted_in_dataset = bool(retrieval and retrieval.has_sufficient_context)

            if expected_in_dataset:
                in_dataset_scores.append(best_score)
            else:
                out_dataset_scores.append(best_score)

            gate_correct = predicted_in_dataset == expected_in_dataset
            if gate_correct:
                retrieval_correct += 1

            expected_id_hit: bool | None = None
            if expected_id:
                id_total += 1
                expected_id_hit = str(expected_id) in matched_ids
                if expected_id_hit:
                    id_hits += 1

            grounded_ok = (
                gate_correct
                if not include_llm
                else ((not expected_in_dataset and fallback_triggered) or (expected_in_dataset and not fallback_triggered))
            )

            rows.append(
                {
                    "case_num": idx,
                    "question": question,
                    "expected_in_dataset": expected_in_dataset,
                    "expected_id": expected_id or "-",
                    "matched_ids": ", ".join(matched_ids) if matched_ids else "NONE",
                    "top_score": round(best_score, 4),
                    "gate_correct": gate_correct,
                    "expected_id_hit": expected_id_hit,
                    "grounded_ok": grounded_ok,
                    "used_llm": used_llm,
                    "latency_ms": elapsed_ms,
                    "answer_preview": answer_preview,
                }
            )

        calibration_pairs = [
            (str(c["question"]), bool(c.get("expected_in_dataset", True))) for c in cases
        ]
        sweep = evaluate_threshold_candidates(
            self.retriever,
            calibration_pairs,
            top_k=top_k,
        )

        return {
            "total_cases": len(cases),
            "threshold": threshold,
            "top_k": top_k,
            "gate_accuracy": round(retrieval_correct / len(cases), 4) if cases else 0.0,
            "topk_id_hit_rate": round(id_hits / id_total, 4) if id_total else 0.0,
            "avg_in_dataset_score": round(
                sum(in_dataset_scores) / len(in_dataset_scores), 4
            )
            if in_dataset_scores
            else 0.0,
            "avg_out_dataset_score": round(
                sum(out_dataset_scores) / len(out_dataset_scores), 4
            )
            if out_dataset_scores
            else 0.0,
            "recommended_threshold": sweep["recommended_threshold"],
            "threshold_sweep": sweep["metrics"],
            "rows": rows,
        }
