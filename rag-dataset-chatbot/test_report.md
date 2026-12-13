# Test Report - RAG-Based Dataset Chatbot

**Execution Date:** 2026-12-13  
**Environment:** Python 3.11.2 (CPU PyTorch, `sentence-transformers==3.4.1`, `faiss-cpu==1.16.1`, `pandas==2.3.3`, `streamlit==1.68.0`, `groq==0.37.1`, `pytest==8.4.2`)  
**Dataset Tested:** `data/college_faq.csv` (24 raw rows, 24 processed records, 0 duplicates, 0 empty rows)  
**Retrieval Settings:** `model=all-MiniLM-L6-v2` (CPU), `top_k=3`, `similarity_threshold=0.35`  
**Groq Model:** `openai/gpt-oss-20b`

---

## 1. Automated Test Suite Summary

Command executed:
```bash
pytest tests/test_chatbot.py -v
```

**Result:** **19 passed, 0 failed**

---

## 2. Test Cases (Questions, Expected Answers, Actual Answers, and Grounding Check)

| # | Category | Question | Expected Answer | Actual Answer (Observed) | Top Match & Score | Correctly Grounded? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Direct factual | *"Where is AIT located?"* | Akshaya Institute of Technology is located in Tumakuru, Karnataka, India (Lingapura Obalapura Post, Koratagere Road, Tumakuru 572106). | Returned the exact Tumakuru, Karnataka address from `AIT002`. | `AIT002` (`0.6910`) | **Yes** |
| **2** | Admission | *"What is the KCET college code for AIT?"* | The previously listed KCET code is `E191` (`AIT022`). | *"The previously listed KCET code is E191."* | `AIT022` (`0.8058`) | **Yes** |
| **3** | Courses | *"Which engineering branches are offered at AIT?"* | CSE, AI&DS, ISE, ECE, Agricultural Engineering, and Mechanical Engineering (`AIT008`). | Listed CSE, AI&DS, ISE, ECE, Agricultural Engineering, and Mechanical Engineering from `AIT008`. | `AIT008` (`0.8271`) | **Yes** |
| **4** | Placements | *"What are the placement statistics at AIT?"* | Verified current placement statistics are not available in this dataset (`AIT011`). | *"Verified current placement statistics are not available in this dataset. Request the latest placement report from the institute."* | `AIT011` (`0.7732`) | **Yes** (No invented numbers) |
| **5** | Paraphrased | *"Can students get financial aid or scholarship support at AIT?"* | Scholarship availability, eligibility, and dates are not verified; contact institute (`AIT007`). | *"Scholarship availability eligibility and application dates are not verified. Contact the institute for current details."* | `AIT007` (`0.7396`) | **Yes** |
| **6** | Hostel | *"Does AIT provide student hostel accommodation?"* | Hostel availability, fees, and facilities are not verified in this dataset (`AIT013`). | *"Hostel availability fees and facilities are not verified in this dataset. Confirm directly with the institute."* | `AIT013` (`0.7294`) | **Yes** |
| **7** | Fees | *"What are the course fees at AIT?"* | Current course-wise fees are not verified; contact admissions office (`AIT006`). | *"Current course wise fees are not verified. Contact the admissions office for the latest fee structure."* | `AIT006` (`0.7121`) | **Yes** |
| **8** | Unsupported | *"What is the dress code for the annual convocation ceremony?"* | `"I could not find this information in the provided dataset."` (without calling LLM) | `"I could not find this information in the provided dataset."` (`used_llm=False`) | `NONE` (`0.2657`) | **Yes** (Refused cleanly) |
| **9** | Out-of-dataset | *"Who won the 2022 FIFA World Cup in Qatar?"* | `"I could not find this information in the provided dataset."` (without calling LLM) | `"I could not find this information in the provided dataset."` (`used_llm=False`) | `NONE` (`0.1738`) | **Yes** (Refused cleanly) |
| **10** | Empty / Invalid | `"   "` (also `""`, `"???"`, `"!@#"`) | `"I could not find this information in the provided dataset."` (without calling LLM) | `"I could not find this information in the provided dataset."` (`used_llm=False`) | `NONE` (`0.0000`) | **Yes** (Refused cleanly) |

---

## 3. Additional Verification Results

| Check | Description | Actual Result | Pass / Fail |
| :--- | :--- | :--- | :--- |
| **Python Compilation** | `python -m py_compile app.py src/*.py tests/test_chatbot.py` | Exited with code `0`. | **Pass** |
| **JSON Loading & Provenance** | `test_load_json_dataset_and_preserve_provenance` | Loaded wrapper JSON (`records`), preserved `J-1` ID, row number `1`, and `LabDoc` source. | **Pass** |
| **Missing Values & Deduplication** | `test_missing_values_and_duplicate_removal` | Removed 1 duplicate and 1 empty row out of 4; retained partial row `R3`. | **Pass** |
| **Empty & Invalid Column Validation** | `test_empty_dataset_and_required_column_validation` | Raised `DatasetError` for empty CSV, header-only CSV, and missing required columns. | **Pass** |
| **Unit-Norm & Single-Pass Embedding** | `test_embeddings_are_normalized_and_not_recomputed_per_query` | Verified L2 norms `≈ 1.0` and confirmed dataset is not re-embedded per question. | **Pass** |
| **Citations, Model Switch & Evaluation** | `test_citations_model_switch_and_evaluation` | Verified `citations` provenance, per-query model switching, and 100% gate/ID hit rate on the 10-case benchmark. | **Pass** |
| **Groq Error Handling** | `test_llm_fallback_and_error_handling` | Verified exact PDF prompt wording and `AuthenticationError` handling without exposing secrets. | **Pass** |
