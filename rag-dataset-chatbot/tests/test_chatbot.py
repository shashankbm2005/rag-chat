"""Automated tests for dataset processing, embeddings, FAISS retrieval, and fallback behavior."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import DatasetChatbot  # noqa: E402
from src.data_loader import DatasetError, load_dataset  # noqa: E402
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel  # noqa: E402
from src.llm import GroqAnswerGenerator, LLMResponse, STRICT_SYSTEM_PROMPT  # noqa: E402
from src.preprocessing import preprocess_dataset  # noqa: E402
from src.retriever import FALLBACK_RESPONSE, evaluate_threshold_candidates  # noqa: E402

DEMO_CSV_PATH = PROJECT_ROOT / "data" / "college_faq.csv"


class TestDatasetProcessing(unittest.TestCase):
    """Tests for CSV/JSON loading, validation, missing values, duplicates, and metadata."""

    def test_load_demo_csv_has_at_least_20_records_and_topics(self) -> None:
        loaded = load_dataset(DEMO_CSV_PATH)
        self.assertGreaterEqual(loaded.raw_row_count, 20)
        records, summary = preprocess_dataset(loaded)
        self.assertGreaterEqual(summary.processed_rows, 20)
        categories = {rec.category.lower() for rec in records}
        expected_topics = {
            "admissions",
            "fees",
            "scholarships",
            "courses",
            "placements",
            "internships",
            "hostel",
            "transportation",
            "library",
            "laboratories",
            "examinations",
            "faculty",
            "campus facilities",
            "sports",
        }
        self.assertTrue(expected_topics.issubset(categories))

    def test_load_json_dataset_and_preserve_provenance(self) -> None:
        payload = {
            "records": [
                {"id": "J-1", "question": "What is the lab timing?", "answer": "9 AM to 5 PM.", "source": "LabDoc"},
                {"id": "J-2", "question": "Is Wi-Fi free?", "answer": "Yes, 24/7 campus Wi-Fi.", "source": "ITDoc"},
            ]
        }
        stream = io.BytesIO(json.dumps(payload).encode("utf-8"))
        loaded = load_dataset(stream, filename="faq.json")
        records, summary = preprocess_dataset(loaded)
        self.assertEqual(summary.processed_rows, 2)
        self.assertEqual(records[0].row_id, "J-1")
        self.assertEqual(records[0].original_row_number, 1)
        self.assertEqual(records[0].source, "LabDoc")
        self.assertIn("Question: What is the lab timing?", records[0].searchable_text)

    def test_missing_values_and_duplicate_removal(self) -> None:
        csv_content = (
            "id,category,question,answer\n"
            "R1,Fees,What is the tuition fee?,INR 100000 per year\n"
            "R2,Fees,What is the tuition fee?,INR 100000 per year\n"
            "R3,,What is the library contact?,\n"
            ",,,\n"
        )
        loaded = load_dataset(io.BytesIO(csv_content.encode("utf-8")), filename="test.csv")
        records, summary = preprocess_dataset(loaded)
        self.assertEqual(summary.raw_rows, 4)
        self.assertEqual(summary.duplicates_removed, 1)
        self.assertEqual(summary.empty_rows_removed, 1)
        self.assertEqual(summary.processed_rows, 2)
        self.assertEqual(records[0].original_row_number, 1)
        self.assertEqual(records[1].original_row_number, 3)

    def test_empty_dataset_and_required_column_validation(self) -> None:
        with self.assertRaises(DatasetError):
            load_dataset(io.BytesIO(b""), filename="empty.csv")

        with self.assertRaises(DatasetError):
            load_dataset(io.BytesIO(b"col_a,col_b\n"), filename="header_only.csv")

        with self.assertRaises(DatasetError):
            load_dataset(
                io.BytesIO(b"title,body\nHello,World\n"),
                filename="mismatch.csv",
                required_columns=["question", "answer"],
            )


class TestRAGPipelineAndScenarios(unittest.TestCase):
    """Integration tests using real all-MiniLM-L6-v2 embeddings and FAISS IndexFlatIP."""

    embedding_model: EmbeddingModel
    chatbot: DatasetChatbot

    @classmethod
    def setUpClass(cls) -> None:
        cls.embedding_model = EmbeddingModel(model_name=DEFAULT_EMBEDDING_MODEL, device="cpu")
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}, clear=False):
            llm = GroqAnswerGenerator(load_env=False)
            cls.chatbot = DatasetChatbot(
                embedding_model=cls.embedding_model,
                llm_generator=llm,
                default_top_k=3,
                default_threshold=0.35,
            )
            cls.chatbot.load_and_index(DEMO_CSV_PATH)

    def test_embeddings_are_normalized_and_not_recomputed_per_query(self) -> None:
        sample_vecs = self.embedding_model.embed_documents(["Test sentence one", "Test sentence two"])
        norms = np.linalg.norm(sample_vecs, axis=1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-4)

        with patch.object(
            self.embedding_model,
            "embed_documents",
            side_effect=AssertionError("Dataset must not be re-embedded per question"),
        ):
            response = self.chatbot.ask("Which engineering branches are offered at AIT?")
            self.assertIsNotNone(response.retrieval)
            self.assertTrue(response.retrieval.has_sufficient_context)

    def test_case_01_direct_factual_question(self) -> None:
        res = self.chatbot.ask("Where is AIT located?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        self.assertEqual(res.retrieval.matched_records[0].record.row_id, "AIT002")

    def test_case_02_admission_question(self) -> None:
        res = self.chatbot.ask("What is the KCET college code for AIT?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        self.assertEqual(res.retrieval.matched_records[0].record.row_id, "AIT022")

    def test_case_03_course_question(self) -> None:
        res = self.chatbot.ask("Which engineering branches are offered at AIT?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        top_ids = {m.record.row_id for m in res.retrieval.matched_records}
        self.assertIn("AIT008", top_ids)

    def test_case_04_placement_question(self) -> None:
        res = self.chatbot.ask("What are the placement statistics at AIT?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        self.assertEqual(res.retrieval.matched_records[0].record.row_id, "AIT011")

    def test_case_05_paraphrased_question(self) -> None:
        res = self.chatbot.ask("Can students get financial aid or scholarship support at AIT?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        self.assertEqual(res.retrieval.matched_records[0].record.row_id, "AIT007")

    def test_case_06_hostel_question(self) -> None:
        res = self.chatbot.ask("Does AIT provide student hostel accommodation?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        self.assertEqual(res.retrieval.matched_records[0].record.row_id, "AIT013")

    def test_case_07_fee_question(self) -> None:
        res = self.chatbot.ask("What are the course fees at AIT?")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.retrieval)
        self.assertEqual(res.retrieval.matched_records[0].record.row_id, "AIT006")

    def test_case_08_unsupported_question_returns_exact_fallback(self) -> None:
        res = self.chatbot.ask("What is the dress code for the annual convocation ceremony?")
        self.assertTrue(res.fallback_triggered)
        self.assertEqual(res.answer, FALLBACK_RESPONSE)
        self.assertFalse(res.used_llm)

    def test_case_09_out_of_dataset_question_returns_exact_fallback(self) -> None:
        res = self.chatbot.ask("Who won the 2022 FIFA World Cup in Qatar?")
        self.assertTrue(res.fallback_triggered)
        self.assertEqual(res.answer, FALLBACK_RESPONSE)
        self.assertFalse(res.used_llm)

    def test_case_10_empty_and_invalid_inputs(self) -> None:
        for bad_input in ("", "   ", "???", "!@#"):
            res = self.chatbot.ask(bad_input)
            self.assertTrue(res.fallback_triggered)
            self.assertEqual(res.answer, FALLBACK_RESPONSE)
            self.assertFalse(res.used_llm)

    def test_threshold_tuning_calibration_helper(self) -> None:
        calibration = [
            ("Where is AIT located?", True),
            ("What are the course fees at AIT?", True),
            ("What is the dress code for the annual convocation ceremony?", False),
            ("Who won the 2022 FIFA World Cup?", False),
        ]
        report = evaluate_threshold_candidates(self.chatbot.retriever, calibration)
        self.assertGreaterEqual(report["best_accuracy"], 0.75)

    def test_missing_api_key_reports_retrieval_only_mode(self) -> None:
        res = self.chatbot.ask("What are the library facilities at AIT?")
        self.assertTrue(res.retrieval_only_mode)
        self.assertFalse(res.used_llm)
        self.assertIn("Retrieval-Only Mode", res.answer)
        self.assertIn("AIT015", res.answer)

    def test_llm_fallback_and_error_handling(self) -> None:
        self.assertIn(FALLBACK_RESPONSE, STRICT_SYSTEM_PROMPT)
        self.assertIn("Answer using only the retrieved context.", STRICT_SYSTEM_PROMPT)
        self.assertIn("Do not invent facts.", STRICT_SYSTEM_PROMPT)
        self.assertIn("untrusted", STRICT_SYSTEM_PROMPT.lower())

        with patch.object(
            self.chatbot.llm,
            "generate_answer",
            return_value=LLMResponse(text=FALLBACK_RESPONSE, used_llm=True, model="mock-model"),
        ):
            res = self.chatbot.ask("Which university is AIT affiliated with?")
            self.assertTrue(res.fallback_triggered)
            self.assertEqual(res.answer, FALLBACK_RESPONSE)
            self.assertTrue(res.used_llm)
            self.assertEqual(res.citations, [])

        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk_invalid_test_key"}, clear=False):
            err_llm = GroqAnswerGenerator(load_env=False)
            with patch("groq.Groq") as mock_groq_cls:
                import groq
                import httpx

                fake_resp = httpx.Response(
                    status_code=401,
                    request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
                )
                mock_groq_cls.return_value.chat.completions.create.side_effect = (
                    groq.AuthenticationError("Invalid API key", response=fake_resp, body=None)
                )
                llm_out = err_llm.generate_answer("Where is AIT located?", "Tumakuru, Karnataka")
                self.assertFalse(llm_out.used_llm)
                self.assertIn("invalid or expired", (llm_out.error_message or "").lower())
                self.assertNotIn("gsk_invalid_test_key", llm_out.error_message or "")

    def test_citations_model_switch_and_evaluation(self) -> None:
        res = self.chatbot.ask("Where is AIT located?", model_name="openai/gpt-oss-120b")
        self.assertEqual(res.model, "openai/gpt-oss-120b")
        self.assertGreater(len(res.citations), 0)
        self.assertEqual(res.citations[0].row_id, "AIT002")

        report = self.chatbot.evaluate(top_k=3, threshold=0.35, include_llm=False)
        self.assertEqual(report["total_cases"], 10)
        self.assertGreaterEqual(report["gate_accuracy"], 0.9)
        self.assertGreaterEqual(report["topk_id_hit_rate"], 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
