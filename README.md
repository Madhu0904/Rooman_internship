# 🎓 SmartStudy AI
### Personalized RAG-Based Learning Assistant with Quiz Generation & Explainability

---

## ✨ Features

| Feature | Details |
|---|---|
| 📂 Document Upload | Upload multiple PDFs; text extracted via PyMuPDF |
| 🧠 RAG Q&A | Ask questions; retrieves relevant chunks then generates answers via Groq |
| 🔍 Explainable AI | Shows source doc, page number, and highlighted chunk for every answer |
| 📝 Quiz Generator | Generates MCQs and short-answer questions from your documents |
| 🤖 Auto Evaluation | Scores your quiz answers with detailed LLM feedback |
| 💬 Chat History | Full conversation memory across turns |
| ⚡ Local Embeddings | Uses `sentence-transformers` — no extra API key needed |

---

## 🚀 Quick Start

### 1. Clone / download the project
```bash
cd smartstudy-ai
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# OR
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key
Open **`config.py`** and replace the placeholder:
```python
GROQ_API_KEY = "PASTE_YOUR_GROQ_API_KEY_HERE"
```
Get a free key at https://console.groq.com

### 5. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🏗️ Project Structure

```
smartstudy-ai/
│
├── app.py                  # Streamlit UI (entry point)
├── config.py               # API keys & hyperparameters ← ADD KEY HERE
├── requirements.txt
│
├── rag/
│   ├── loader.py           # PDF text extraction (PyMuPDF)
│   ├── chunker.py          # Text splitting with overlap
│   ├── embeddings.py       # ChromaDB vector store management
│   ├── retriever.py        # Top-k chunk retrieval
│   └── generator.py        # Groq LLM answer generation
│
├── quiz/
│   ├── quiz_generator.py   # MCQ + short-answer generation
│   └── evaluator.py        # Answer scoring & feedback
│
├── utils/
│   └── helpers.py          # Shared utilities
│
└── data/
    ├── uploads/            # Saved PDF files
    └── vectorstore/        # ChromaDB persistent store
```

---

## ⚙️ Configuration (`config.py`)

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | `""` | **Required** — your Groq key |
| `GROQ_MODEL` | `llama3-8b-8192` | Groq model to use |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K_RESULTS` | `5` | Chunks retrieved per query |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |

---

## 💡 Tips

- **Re-upload same PDF**: Safe — embeddings are upserted (no duplicates)
- **Switch documents**: Upload more PDFs anytime via the sidebar
- **Quiz topics**: Use keywords from your documents for best results
- **Embedding speed**: First-run downloads the embedding model (~90 MB); subsequent runs use cache

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **LLM**: Groq API (Llama 3)
- **RAG Pipeline**: LangChain
- **Vector DB**: ChromaDB (local, persistent)
- **PDF Parsing**: PyMuPDF (fitz)
- **Embeddings**: sentence-transformers (local, free)
