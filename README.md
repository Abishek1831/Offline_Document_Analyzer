# SecondBrain — Offline Document Analyzer (Obsidian Neural Edition)

An offline AI document intelligence workspace powered by **React + TypeScript + Tailwind CSS**, **FastAPI**, **ChromaDB**, **Ollama**, and `sentence-transformers/all-MiniLM-L6-v2` embeddings.

## Architecture

- **`frontend/`** — Modern **React 18 + Vite + TypeScript + Tailwind CSS v4** workspace featuring:
  - **Chat**: Structured prompt & answer cards, GFM Markdown rendering, SSE token streaming, `@filename` targeting, response style presets (*Precise / Balanced / Creative*), thumbs up/down feedback, one-click clipboard copy, regenerate, inline rename, pin, search, and Markdown export.
  - **Documents**: Drag-and-drop multi-file uploader supporting **PDF, TXT, DOCX, CSV, and XLSX**, document cards with *Chat / Summary / Inspect* quick actions, and a Chunk & Table Inspector.
  - **Analytics**: Workspace KPIs, chunks-per-document distribution, live Ollama health monitor, and bulk conversation JSON export.
- **`backend/`** — **FastAPI** server exposing REST + SSE streaming endpoints while reusing the local `./second_brain_db` ChromaDB collection, `./knowledge_base`, and `./conversations`.
- **`web_app.py`** — Redesigned Streamlit Obsidian Neural edition (alternative Python-only UI).
- **`app.py`** — Original Streamlit prototype with a flat JSON/NumPy index.

## Setup & Run

### 1. Prerequisites
- Python 3.10+
- Node.js 18+
- [Ollama](https://ollama.com/) installed and running locally

```bash
ollama pull gemma3:1b
ollama serve
```

### 2. Backend (FastAPI)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

### 3. Frontend (React + Vite + TypeScript)
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` requests directly to `http://localhost:8000`.

### Optional: Streamlit UI
```bash
streamlit run web_app.py
```
