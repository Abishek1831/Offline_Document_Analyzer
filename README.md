# SecondBrain — Offline Document Analyzer

An offline AI document assistant powered by **Ollama**, **Streamlit**, **ChromaDB**, and `sentence-transformers/all-MiniLM-L6-v2` embeddings. Ask questions, summarize PDFs, inspect extracted tables, and keep persistent conversation history entirely on your machine.

## Features (`web_app.py`)
- **Offline RAG**: Uploads PDFs into a local ChromaDB vector store (`./second_brain_db`) using `pdfplumber` for text and table extraction.
- **Query Routing**: Automatic routing for Document Summary, Full Content, Table Analysis, MMR RAG search, and general chat fallback.
- **Persistent Conversations**: Auto-titled chat history grouped by date (`./conversations`), plus Markdown export.
- **File Filtering**: Filter by document in the sidebar or inline with `@filename`.
- **Ollama Streaming**: Streams responses token-by-token and lets you switch between locally installed Ollama models.
- **Controls**: Regenerate the latest response and give thumbs up/down feedback.

> `app.py` is an earlier prototype supporting `.pdf`, `.txt`, `.docx`, `.csv`, and `.xlsx` via a flat JSON/NumPy index (`./local_index`) and a local folder picker.

## Setup

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally

Pull a model (default is `gemma3:1b` for `web_app.py`, `llama3` for `app.py`):
```bash
ollama pull gemma3:1b
ollama serve
```

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the App
Primary app (ChromaDB + persistent chat):
```bash
streamlit run web_app.py
```

Legacy prototype (multi-format folder index):
```bash
streamlit run app.py
```
For `app.py`, demo login credentials default to `admin` / `1234` and can be overridden with the `DEMO_USERNAME` and `DEMO_PASSWORD` environment variables.
