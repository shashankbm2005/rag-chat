# RAG-Based Dataset Chatbot

A modular, CPU-friendly Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Pandas**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **FAISS CPU (`IndexFlatIP`)**, **Groq API**, and **Streamlit**.

> **Dataset Notice:** The bundled `data/college_faq.csv` file is a demonstration FAQ dataset for Akshaya Institute of Technology (AIT). Entries marked `Not Verified` or `Verify` should be confirmed against official institute documents before production use.

---

## 1. Project Overview

The **RAG-Based Dataset Chatbot** answers user questions strictly from a supplied or uploaded CSV/JSON dataset. Whenever the dataset does not contain relevant information—measured by a configurable cosine-similarity threshold and enforced by a strict LLM system prompt—the chatbot returns this exact fallback response without hallucinating:

```text
I could not find this information in the provided dataset.
```

If no `GROQ_API_KEY` is configured, the application safely enters **Retrieval-Only Testing Mode**, displaying the retrieved dataset records, similarity scores, and setup instructions instead of fabricating an LLM response.

---

## 2. Problem Statement

General-purpose LLMs frequently hallucinate facts, mix outside knowledge into answers, or guess missing details when asked about organization-specific datasets (such as college admissions, fee schedules, or internal FAQs). This project solves that problem by grounding every response in deterministic vector retrieval over the user's dataset and blocking generation whenever semantic similarity falls below a configurable confidence threshold.

---

## 3. What is RAG (Retrieval-Augmented Generation)?

**Retrieval-Augmented Generation (RAG)** separates **knowledge storage/retrieval** from **language generation**:

1. **Indexing (Offline / On Dataset Load):** Each row of the CSV/JSON dataset is cleaned, converted into structured searchable text, encoded into a dense 384-dimensional vector using `all-MiniLM-L6-v2`, L2-normalized, and stored in a FAISS `IndexFlatIP` vector index.
2. **Retrieval (Per User Query):** The user's question is encoded with the same embedding model, normalized, and compared against the FAISS index using inner product (equivalent to cosine similarity on unit vectors).
3. **Threshold Gating (Hallucination Prevention):** Only records whose similarity score meets or exceeds `similarity_threshold` are kept. If none qualify, the chatbot immediately returns `"I could not find this information in the provided dataset."` without calling the LLM.
4. **Grounded Generation (Groq LLM):** If sufficient context is retrieved, only the matched records and the user question are sent to the Groq API with a strict system prompt forbidding outside knowledge and treating dataset content as untrusted data.

---

## 4. Architecture

```text
CSV / JSON File (Demo or User Upload)
        │
        ▼
[src/data_loader.py]       Load CSV/JSON, validate columns & file integrity
        │
        ▼
[src/preprocessing.py]     Handle missing values, remove duplicates, preserve Row IDs/Source
        │
        ▼
[src/embeddings.py]        Embed once on CPU using all-MiniLM-L6-v2 + L2-normalize
        │
        ▼
[src/vector_store.py]      Store unit vectors in FAISS IndexFlatIP (doc_index -> Record)
        │
        ▼  (Per Question)
[src/retriever.py]         Embed query -> FAISS top-K search -> Filter by threshold
        │
        ├── Best score < threshold ──► Exact Fallback (LLM NOT called)
        │
        └── Context found ──► [src/llm.py] Groq SDK + Strict System Prompt ──► Grounded Answer
                                    │
                                    └── No GROQ_API_KEY ──► Retrieval-Only Mode (Shows records)
```

---

## 5. Technology Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.10+ | Core runtime |
| Data Processing | Pandas | CSV & JSON parsing, column validation, cleaning |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | 384-dim semantic embeddings on CPU |
| Vector Search | `faiss-cpu` (`IndexFlatIP`) | Exact cosine similarity search over normalized vectors |
| LLM Inference | Official `groq` Python SDK | Fast grounded answer generation |
| UI Framework | Streamlit | Interactive chat UI, sidebar settings, source inspection |
| Configuration | `python-dotenv` | Environment variable management from `.env` |
| Testing | `pytest` / `unittest` | Automated unit & integration tests |

---

## 6. Folder Structure

```text
rag-dataset-chatbot/
├── data/
│   └── college_faq.csv          # 24 demonstration FAQ records across core college topics
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # CSV/JSON loader and column validator
│   ├── preprocessing.py         # Missing value handling, deduplication, provenance
│   ├── embeddings.py            # CPU SentenceTransformer wrapper + L2 normalization
│   ├── vector_store.py          # FAISS IndexFlatIP storage and search
│   ├── retriever.py             # Top-K retrieval, threshold gating & tuning helper
│   ├── llm.py                   # Groq SDK integration, strict prompt & error handling
│   └── chatbot.py               # End-to-end RAG orchestrator
├── tests/
│   └── test_chatbot.py          # Automated dataset, retrieval, fallback & error tests
├── app.py                       # Streamlit web interface
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── .gitignore                   # Excludes .env, .venv, __pycache__, secrets
├── README.md                    # Project documentation
└── test_report.md               # Executed test cases and real results
```

---

## 7. Installation Instructions (Windows Laptop, No GPU Required)

### Prerequisites
- **Python 3.10 or 3.11+** installed from [python.org](https://www.python.org/downloads/) (check **"Add Python to PATH"** during setup).
- Internet access on first launch to install packages and download `all-MiniLM-L6-v2` (~90 MB) from Hugging Face.

### Step 1: Open Command Prompt or PowerShell in the project folder
```powershell
cd rag-dataset-chatbot
```

### Step 2: Create and activate a virtual environment
**PowerShell:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Command Prompt (cmd.exe):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3: Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(Optional on slow connections: if you want to ensure PyTorch downloads only the smaller CPU wheel before installing `sentence-transformers`, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first, then `pip install -r requirements.txt`.)*

---

## 8. Groq API Configuration

1. Create a free API key at [https://console.groq.com/keys](https://console.groq.com/keys).
2. Copy `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```
3. Open `.env` in a text editor and set your key and preferred Groq model:
   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   ```
4. Never commit `.env` to Git (`.gitignore` excludes it automatically).

---

## 9. Running the Application

Start the Streamlit app from inside `rag-dataset-chatbot/`:

```powershell
streamlit run app.py
```

Then open the local URL printed in the terminal (typically `http://localhost:8501`).

### Using the Interface
- **Sidebar:** Switch between the bundled demo dataset (`college_faq.csv`) or upload your own `.csv`/`.json` file, adjust **Top-K** and **Similarity Threshold**, view indexed row counts, check Groq API status, or clear conversation history.
- **Chat Area:** Ask questions in natural language. Expand **Retrieved Source Records** below any assistant reply to inspect exact record IDs, original row numbers, source documents, and cosine similarity scores.

---

## 10. Sample Questions (Demo Dataset)

- *"Where is AIT located?"*
- *"Which engineering branches are offered at AIT?"*
- *"What is the KCET college code for AIT?"*
- *"Is the CSE programme NBA accredited?"*
- *"What are the course fees at AIT?"*
- *"What are the placement statistics at AIT?"*
- *"Does AIT provide student hostel accommodation?"*
- *"Who won the 2022 FIFA World Cup in Qatar?"* *(Expected fallback response)*

---

## 11. Running Automated Tests

Run the full automated test suite from inside `rag-dataset-chatbot/`:

```powershell
pytest tests/test_chatbot.py -v
```

Or using Python's built-in `unittest`:

```powershell
python -m unittest tests/test_chatbot.py -v
```

---

## 12. Features & Deliverables Checklist

### Implemented Core & Bonus Features
- **CSV & JSON Support:** Upload custom `.csv` or `.json` datasets from the sidebar or test with the bundled `data/college_faq.csv`.
- **Source Citations & Similarity Scores:** Every answer displays inline row citations (`row_id`, original row number, similarity score) plus expandable retrieved source rows.
- **Multiple LLM Options:** Switch between Groq models (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `allam-2-7b`, or a custom model ID) from the sidebar.
- **Evaluation Tab:** Built-in **Evaluation** tab in `app.py` to benchmark retrieval gate accuracy, Top-K hit rate, similarity separation, and threshold sweep (`0.25` to `0.50`).

### Assignment Submission Checklist
1. Source dataset (`data/college_faq.csv`)
2. Python source code (`src/*.py`, `app.py`, `tests/test_chatbot.py`)
3. `requirements.txt`
4. `README.md` (setup & run instructions)
5. `test_report.md` (10+ questions, expected/actual answers, and grounding check)
6. **Screenshots:** Launch `streamlit run app.py` locally and capture screenshots of the chat response, source citations/retrieved records, fallback response on an out-of-dataset question, and the Evaluation tab into a `screenshots/` folder before submitting.

---

## 13. Known Limitations

1. **Row-Level Chunking:** Each CSV/JSON row is embedded as a single record. Very long text fields (>256-512 tokens) in custom datasets may be truncated by `all-MiniLM-L6-v2` unless split into smaller rows/chunks beforehand.
2. **Threshold Sensitivity:** Semantic similarity scores depend on phrasing and domain vocabulary. Domain-adjacent unsupported questions can occasionally score above a low retrieval threshold; the strict Groq system prompt acts as a second safety layer to still return the exact fallback message.
3. **In-Memory Index:** The FAISS `IndexFlatIP` index lives in memory per dataset session (`st.session_state`), which is ideal for small-to-medium CSV/JSON datasets on a laptop without a database.
4. **Live Groq Key Required for Natural-Language Synthesis:** Without a valid active `GROQ_API_KEY` (and project-enabled model), the chatbot operates in Retrieval-Only Testing Mode and displays matched rows instead of synthesized prose.
