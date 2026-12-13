"""Local HTTP bridge exposing the rag-dataset-chatbot Python engine over HTTP."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
APP_DIR = ROOT_DIR / "rag-dataset-chatbot"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.chatbot import DEFAULT_BENCHMARK_CASES, DatasetChatbot  # noqa: E402
from src.data_loader import DatasetError  # noqa: E402
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel  # noqa: E402
from src.llm import AVAILABLE_GROQ_MODELS, GroqAnswerGenerator  # noqa: E402
from src.retriever import FALLBACK_RESPONSE  # noqa: E402

load_dotenv(APP_DIR / ".env", override=True)

DEFAULT_DATASET_PATH = APP_DIR / "data" / "college_faq.csv"
HOST = "127.0.0.1"
PORT = int(os.getenv("RAG_BRIDGE_PORT") or 8505)

_lock = threading.Lock()
_embedding_model = EmbeddingModel(
    model_name=(os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip(),
    device="cpu",
)
_llm_generator = GroqAnswerGenerator(load_env=False)
_chatbot = DatasetChatbot(
    embedding_model=_embedding_model,
    llm_generator=_llm_generator,
    default_top_k=int(os.getenv("DEFAULT_TOP_K") or 3),
    default_threshold=float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD") or 0.35),
)
_chatbot.load_and_index(DEFAULT_DATASET_PATH)


def _status_payload() -> dict:
    llm_status = _chatbot.get_llm_status()
    summary = _chatbot.summary
    loaded = _chatbot.loaded_dataset
    models = list(dict.fromkeys([llm_status.model, *AVAILABLE_GROQ_MODELS]))
    return {
        "ok": True,
        "fallback_response": FALLBACK_RESPONSE,
        "available_models": models,
        "llm": {
            "configured": llm_status.configured,
            "model": llm_status.model,
            "message": llm_status.message,
        },
        "dataset": {
            "source_name": loaded.source_name if loaded else "",
            "processed_rows": summary.processed_rows if summary else 0,
            "raw_rows": summary.raw_rows if summary else 0,
            "duplicates_removed": summary.duplicates_removed if summary else 0,
            "empty_rows_removed": summary.empty_rows_removed if summary else 0,
            "is_demo": bool(loaded and loaded.source_name == DEFAULT_DATASET_PATH.name),
        },
    }


class BridgeHandler(BaseHTTPRequestHandler):
    """Thread-safe HTTP JSON handler for the Python RAG engine."""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health" or self.path == "/status":
            with _lock:
                self._send_json(200, _status_payload())
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            data = self._read_json_body()
        except Exception:
            self._send_json(400, {"error": "Invalid JSON payload"})
            return

        if self.path == "/ask":
            question = data.get("question")
            top_k = int(data.get("top_k", 3))
            threshold = float(data.get("threshold", 0.35))
            model_name = data.get("model")
            with _lock:
                res = _chatbot.ask(
                    question=question,
                    top_k=top_k,
                    threshold=threshold,
                    model_name=model_name,
                )
            candidates = []
            matched_ids = []
            best_score = 0.0
            used_threshold = threshold
            if res.retrieval is not None:
                best_score = res.retrieval.best_score
                used_threshold = res.retrieval.threshold
                matched_ids = [r.record.doc_index for r in res.retrieval.matched_records]
                for c in res.retrieval.all_candidates:
                    candidates.append(
                        {
                            "rank": c.rank,
                            "doc_index": c.record.doc_index,
                            "row_id": c.record.row_id,
                            "original_row_number": c.record.original_row_number,
                            "source": c.record.source,
                            "score": c.score,
                            "text": c.record.searchable_text,
                        }
                    )
            citations = [
                {
                    "row_id": cit.row_id,
                    "original_row_number": cit.original_row_number,
                    "source": cit.source,
                    "score": cit.score,
                }
                for cit in res.citations
            ]
            self._send_json(
                200,
                {
                    "question": res.question,
                    "answer": res.answer,
                    "used_llm": res.used_llm,
                    "fallback_triggered": res.fallback_triggered,
                    "retrieval_only_mode": res.retrieval_only_mode,
                    "model": res.model,
                    "error_message": res.error_message,
                    "best_score": best_score,
                    "threshold": used_threshold,
                    "matched_ids": matched_ids,
                    "candidates": candidates,
                    "citations": citations,
                },
            )
            return

        if self.path == "/evaluate":
            top_k = int(data.get("top_k", 3))
            threshold = float(data.get("threshold", 0.35))
            include_llm = bool(data.get("include_llm", False))
            model_name = data.get("model")
            with _lock:
                report = _chatbot.evaluate(
                    benchmark_cases=DEFAULT_BENCHMARK_CASES,
                    top_k=top_k,
                    threshold=threshold,
                    include_llm=include_llm,
                    model_name=model_name,
                )
            self._send_json(200, report)
            return

        if self.path == "/upload":
            filename = str(data.get("filename") or "uploaded.csv")
            content_b64 = data.get("content_base64") or ""
            try:
                raw_bytes = base64.b64decode(content_b64)
                with _lock:
                    _chatbot.load_and_index(io.BytesIO(raw_bytes), filename=filename)
                    payload = _status_payload()
                self._send_json(200, payload)
            except DatasetError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"Failed to index dataset: {exc}"})
            return

        if self.path == "/reset-dataset":
            try:
                with _lock:
                    _chatbot.load_and_index(DEFAULT_DATASET_PATH)
                    payload = _status_payload()
                self._send_json(200, payload)
            except Exception as exc:
                self._send_json(500, {"error": f"Failed to reset dataset: {exc}"})
            return

        self._send_json(404, {"error": "Not found"})


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), BridgeHandler)
    print(f"Python RAG HTTP bridge listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()
