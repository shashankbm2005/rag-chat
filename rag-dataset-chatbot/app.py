"""Streamlit interface for the RAG-Based Dataset Chatbot."""

from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Ensure local 'src' imports resolve cleanly regardless of launch directory on Windows/Linux
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import ChatAnswer, DEFAULT_BENCHMARK_CASES, DatasetChatbot  # noqa: E402
from src.data_loader import DatasetError  # noqa: E402
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, EmbeddingModel  # noqa: E402
from src.llm import AVAILABLE_GROQ_MODELS, GroqAnswerGenerator  # noqa: E402
from src.retriever import FALLBACK_RESPONSE  # noqa: E402

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "college_faq.csv"
SAMPLE_QUESTIONS = [
    "Which engineering branches are offered at AIT?",
    "Where is AIT located?",
    "What is the KCET college code for AIT?",
    "Is the CSE programme NBA accredited?",
    "What are the course fees at AIT?",
]


@st.cache_resource(show_spinner="Loading sentence-transformer embedding model (all-MiniLM-L6-v2)...")
def get_cached_embedding_model(model_name: str) -> EmbeddingModel:
    """Load and cache the CPU SentenceTransformer model once across sessions."""
    return EmbeddingModel(model_name=model_name, device="cpu")


def _compute_dataset_signature(raw_bytes: bytes, source_name: str) -> str:
    """Compute a stable hash to avoid re-embedding the same dataset across questions."""
    digest = hashlib.sha256()
    digest.update(source_name.encode("utf-8", errors="ignore"))
    digest.update(b"::")
    digest.update(raw_bytes)
    return digest.hexdigest()


def _render_citations(citations: list[dict[str, Any]]) -> None:
    """Render concise source citations below grounded answers."""
    if not citations:
        return
    formatted = ", ".join(
        f"`{c['row_id']}` (Row {c['original_row_number']}, {c['score']:.3f})"
        for c in citations
    )
    st.caption(f"Source Citations: {formatted}")


def _render_retrieved_records(message: dict[str, Any]) -> None:
    """Render expandable retrieved source records and similarity scores."""
    candidates = message.get("candidates") or []
    matched_ids = set(message.get("matched_ids") or [])
    threshold = message.get("threshold")

    if not candidates:
        return

    matched_count = len(matched_ids)
    expander_label = (
        f"Retrieved Source Records ({matched_count} matched / {len(candidates)} inspected"
        + (f", threshold {threshold:.2f})" if threshold is not None else ")")
    )

    with st.expander(expander_label, expanded=False):
        for item in candidates:
            is_matched = item["doc_index"] in matched_ids
            badge = "Above threshold" if is_matched else "Below threshold"
            st.markdown(
                f"**Rank {item['rank']} — {item['row_id']}** "
                f"(Original Row `{item['original_row_number']}` | "
                f"Similarity: `{item['score']:.4f}` | Status: `{badge}`)"
            )
            st.caption(f"Source: {item['source']}")
            st.text(item["text"])
            st.divider()


def _serialize_answer_for_history(result: ChatAnswer) -> dict[str, Any]:
    """Convert a ChatAnswer into a session-state-safe message dictionary."""
    candidates_data: list[dict[str, Any]] = []
    matched_ids: list[int] = []
    threshold = None
    best_score = None

    if result.retrieval is not None:
        threshold = result.retrieval.threshold
        best_score = result.retrieval.best_score
        matched_ids = [r.record.doc_index for r in result.retrieval.matched_records]
        for r in result.retrieval.all_candidates:
            candidates_data.append(
                {
                    "rank": r.rank,
                    "doc_index": r.record.doc_index,
                    "row_id": r.record.row_id,
                    "original_row_number": r.record.original_row_number,
                    "source": r.record.source,
                    "score": r.score,
                    "text": r.record.searchable_text,
                }
            )

    citations_data = [
        {
            "row_id": c.row_id,
            "original_row_number": c.original_row_number,
            "source": c.source,
            "score": c.score,
        }
        for c in result.citations
    ]

    return {
        "role": "assistant",
        "content": result.answer,
        "used_llm": result.used_llm,
        "fallback_triggered": result.fallback_triggered,
        "retrieval_only_mode": result.retrieval_only_mode,
        "error_message": result.error_message,
        "threshold": threshold,
        "best_score": best_score,
        "matched_ids": matched_ids,
        "candidates": candidates_data,
        "citations": citations_data,
    }


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "dataset_signature" not in st.session_state:
        st.session_state.dataset_signature = None
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "eval_report" not in st.session_state:
        st.session_state.eval_report = None


def _render_evaluation_tab(
    chatbot: DatasetChatbot,
    top_k: int,
    similarity_threshold: float,
    selected_model: str,
    llm_configured: bool,
) -> None:
    """Render an interactive evaluation page comparing retrieval accuracy and answer grounding."""
    st.subheader("Retrieval & Grounding Evaluation")
    st.caption(
        "Compare FAISS retrieval accuracy, similarity-score separation between in-dataset and "
        "out-of-dataset questions, and threshold sweep performance."
    )

    col_opt1, col_opt2 = st.columns([2, 1])
    include_llm = col_opt1.checkbox(
        "Also evaluate live Groq LLM answer generation (uses API quota)",
        value=False,
        disabled=not llm_configured,
    )
    run_clicked = col_opt2.button(
        "Run Benchmark Evaluation",
        type="primary",
        use_container_width=True,
    )

    if run_clicked:
        with st.spinner("Running benchmark evaluation across 10 test questions..."):
            st.session_state.eval_report = chatbot.evaluate(
                benchmark_cases=DEFAULT_BENCHMARK_CASES,
                top_k=top_k,
                threshold=similarity_threshold,
                include_llm=include_llm,
                model_name=selected_model,
            )

    report = st.session_state.eval_report
    if report is None:
        st.info("Click **Run Benchmark Evaluation** to measure retrieval accuracy and grounding quality.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Threshold Gate Accuracy", f"{report['gate_accuracy'] * 100:.1f}%")
    m2.metric("Top-K Expected ID Hit Rate", f"{report['topk_id_hit_rate'] * 100:.1f}%")
    m3.metric("Avg In-Dataset Score", f"{report['avg_in_dataset_score']:.3f}")
    m4.metric("Avg Out-of-Dataset Score", f"{report['avg_out_dataset_score']:.3f}")

    st.caption(
        f"Recommended threshold from sweep: `{report['recommended_threshold']:.2f}` "
        f"(Evaluated at Top-K = `{report['top_k']}`, Active Threshold = `{report['threshold']:.2f}`)"
    )

    st.markdown("#### Per-Question Benchmark Results")
    st.dataframe(pd.DataFrame(report["rows"]), use_container_width=True, hide_index=True)

    st.markdown("#### Threshold Calibration Sweep")
    st.dataframe(pd.DataFrame(report["threshold_sweep"]), use_container_width=True, hide_index=True)


def main() -> None:
    """Run the Streamlit RAG-Based Dataset Chatbot application."""
    st.set_page_config(
        page_title="RAG-Based Dataset Chatbot",
        layout="wide",
    )
    _init_session_state()

    embedding_model_name = (
        os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    ).strip() or DEFAULT_EMBEDDING_MODEL
    default_top_k = int(os.getenv("DEFAULT_TOP_K") or 3)
    default_threshold = float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD") or 0.35)

    llm_generator = GroqAnswerGenerator(load_env=True)
    base_model = llm_generator.model
    model_options = list(dict.fromkeys([base_model, *AVAILABLE_GROQ_MODELS, "Custom..."]))

    # Sidebar Controls & Metadata
    with st.sidebar:
        st.header("Dataset & Retrieval Settings")

        dataset_mode = st.radio(
            "Dataset Source",
            options=["Demo College FAQ (college_faq.csv)", "Upload CSV or JSON"],
            index=0,
        )

        uploaded_file = None
        if dataset_mode == "Upload CSV or JSON":
            uploaded_file = st.file_uploader(
                "Upload a .csv or .json file",
                type=["csv", "json"],
                help="Uploaded datasets are processed locally in memory and indexed once.",
            )

        st.divider()
        st.subheader("Retrieval Parameters")
        top_k = st.slider(
            "Top-K Retrieved Records",
            min_value=1,
            max_value=10,
            value=max(1, min(10, default_top_k)),
            step=1,
            help="Maximum number of semantically similar dataset records to inspect.",
        )
        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.00,
            max_value=0.95,
            value=max(0.0, min(0.95, default_threshold)),
            step=0.05,
            help=(
                "Minimum cosine similarity required to accept retrieved context. "
                "Queries scoring below this threshold return the exact fallback message "
                "without calling the LLM."
            ),
        )

        st.divider()
        st.subheader("Groq LLM Configuration")
        chosen_option = st.selectbox(
            "Groq Model",
            options=model_options,
            index=0,
            help="Switch between available open-weight Groq models.",
        )
        if chosen_option == "Custom...":
            selected_model = st.text_input("Custom Groq Model ID", value=base_model).strip() or base_model
        else:
            selected_model = chosen_option
        llm_generator.set_model(selected_model)
        llm_status = llm_generator.get_status()

        if llm_status.configured:
            st.success(f"Configured | Active Model: `{llm_status.model}`")
        else:
            st.warning(
                "Not Configured — Retrieval-Only Testing Mode\n\n"
                "Set `GROQ_API_KEY` in `.env` to enable Groq LLM answer generation."
            )

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Load embedding model once
    try:
        embedding_model = get_cached_embedding_model(embedding_model_name)
    except EmbeddingError as exc:
        st.title("RAG-Based Dataset Chatbot")
        st.error(f"Embedding Model Error: {exc}")
        st.stop()

    # Resolve active dataset bytes and filename
    dataset_bytes: bytes | None = None
    dataset_name: str = ""
    is_demo_dataset = dataset_mode == "Demo College FAQ (college_faq.csv)"

    if is_demo_dataset:
        if not DEFAULT_DATASET_PATH.exists():
            st.error(
                f"Default dataset not found at '{DEFAULT_DATASET_PATH}'. "
                "Please upload a CSV or JSON file from the sidebar."
            )
            st.stop()
        dataset_bytes = DEFAULT_DATASET_PATH.read_bytes()
        dataset_name = DEFAULT_DATASET_PATH.name
    elif uploaded_file is not None:
        dataset_bytes = uploaded_file.getvalue()
        dataset_name = uploaded_file.name
    else:
        st.title("RAG-Based Dataset Chatbot")
        st.caption(
            "Answers are generated strictly from the supplied CSV or JSON dataset using "
            "Sentence Transformers, FAISS similarity search, and Groq."
        )
        st.info("Upload a CSV or JSON dataset in the sidebar to begin, or switch to the Demo College FAQ.")
        st.stop()

    # Build/reuse FAISS index only when the dataset changes
    dataset_sig = _compute_dataset_signature(dataset_bytes, dataset_name)
    if st.session_state.dataset_signature != dataset_sig or st.session_state.chatbot is None:
        try:
            with st.spinner(f"Processing and indexing '{dataset_name}'..."):
                bot = DatasetChatbot(
                    embedding_model=embedding_model,
                    llm_generator=llm_generator,
                    default_top_k=top_k,
                    default_threshold=similarity_threshold,
                )
                bot.load_and_index(io.BytesIO(dataset_bytes), filename=dataset_name)
                st.session_state.chatbot = bot
                st.session_state.dataset_signature = dataset_sig
                st.session_state.messages = []
                st.session_state.eval_report = None
        except (DatasetError, EmbeddingError, Exception) as exc:
            st.title("RAG-Based Dataset Chatbot")
            st.error(f"Dataset Indexing Error: {exc}")
            st.stop()

    chatbot: DatasetChatbot = st.session_state.chatbot
    chatbot.llm = llm_generator

    # Sidebar Dataset Information
    with st.sidebar:
        st.divider()
        st.subheader("Dataset Information")
        if chatbot.summary and chatbot.loaded_dataset:
            st.markdown(f"**File:** `{chatbot.loaded_dataset.source_name}`")
            col_a, col_b = st.columns(2)
            col_a.metric("Indexed Rows", chatbot.summary.processed_rows)
            col_b.metric("Raw Rows", chatbot.summary.raw_rows)
            if chatbot.summary.duplicates_removed > 0:
                st.caption(f"Duplicates removed: {chatbot.summary.duplicates_removed}")
            if chatbot.summary.empty_rows_removed > 0:
                st.caption(f"Empty rows removed: {chatbot.summary.empty_rows_removed}")
            st.caption(f"Embedding model: `{embedding_model_name}` (CPU)")
            if is_demo_dataset:
                st.info(
                    "Demonstration Notice: `college_faq.csv` is a sample dataset for "
                    "demonstration and testing. Entries marked 'Not Verified' or 'Verify' "
                    "should be confirmed against official institute sources."
                )

    # Header & Tabs
    st.title("RAG-Based Dataset Chatbot")
    st.caption(
        "Answers are strictly grounded in the supplied dataset. If the dataset does not contain "
        f"an answer, the chatbot returns: \"{FALLBACK_RESPONSE}\""
    )

    tab_chat, tab_eval = st.tabs(["Chatbot", "Evaluation"])

    with tab_chat:
        if is_demo_dataset:
            with st.expander("Sample Questions for Demo College FAQ", expanded=False):
                cols = st.columns(len(SAMPLE_QUESTIONS))
                for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
                    if cols[idx].button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = sample_q

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    if message.get("error_message") and not message.get("fallback_triggered"):
                        st.warning(message["error_message"])
                    st.markdown(message["content"])
                    _render_citations(message.get("citations") or [])
                    if message.get("best_score") is not None:
                        st.caption(
                            f"Top similarity score: `{message['best_score']:.4f}` "
                            f"(Threshold: `{message['threshold']:.2f}`)"
                        )
                    _render_retrieved_records(message)
                else:
                    st.markdown(message["content"])

        user_input = st.chat_input("Ask a question about the dataset...")
        active_query = user_input or st.session_state.pending_prompt
        st.session_state.pending_prompt = None

        if active_query is not None:
            st.session_state.messages.append({"role": "user", "content": active_query})
            with st.chat_message("user"):
                st.markdown(active_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching dataset and generating response..."):
                    result = chatbot.ask(
                        question=active_query,
                        top_k=top_k,
                        threshold=similarity_threshold,
                        model_name=selected_model,
                    )

                if result.error_message and not result.fallback_triggered:
                    st.warning(result.error_message)

                st.markdown(result.answer)

                serialized = _serialize_answer_for_history(result)
                _render_citations(serialized.get("citations") or [])
                if result.retrieval is not None:
                    st.caption(
                        f"Top similarity score: `{result.retrieval.best_score:.4f}` "
                        f"(Threshold: `{result.retrieval.threshold:.2f}`)"
                    )

                _render_retrieved_records(serialized)
                st.session_state.messages.append(serialized)

    with tab_eval:
        _render_evaluation_tab(
            chatbot=chatbot,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            selected_model=selected_model,
            llm_configured=llm_status.configured,
        )


if __name__ == "__main__":
    main()
