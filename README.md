# SecondBrain — Offline Document Analyzer (Obsidian Neural Edition)

An offline AI document intelligence workspace powered by **React + TypeScript + Tailwind CSS**, **FastAPI**, **ChromaDB**, **Ollama**, and `sentence-transformers/all-MiniLM-L6-v2` embeddings.

## Quick Start (One-Click on Windows)

1. Install [Ollama](https://ollama.com/) and pull a model once:
   ```bash
   ollama pull gemma3:1b
   ```
2. Double-click **`setup.bat`** once to create `.venv`, install dependencies, and build the React UI.
3. Double-click **`start.bat`** anytime (or create a Desktop shortcut to it) — it starts Ollama (if needed), launches SecondBrain on a **single port (`http://127.0.0.1:8000`)**, and opens your browser automatically!

## Features

- **Intro Landing Page**: Opens with the custom SecondBrain SVG logo, live Ollama status, and indexed document count before entering the workspace.
- **Chat**: Structured prompt & answer cards, GFM Markdown rendering, live SSE token streaming, **`@` multi-document mention popup** (select one or multiple docs to compare/analyze together), response style presets (*Precise / Balanced / Creative*), inline rename, pin/unpin, search, thumbs up/down feedback, copy, regenerate, and Markdown export.
- **Documents**: Drag-and-drop multi-file uploader supporting **PDF, TXT, DOCX, CSV, and XLSX**, document library cards (*Chat / Summary / Inspect*), and a Chunk & Table Inspector.
- **Analytics**: Workspace KPIs, chunks-per-document distribution, live Ollama health monitor, and bulk conversation JSON export.

## Manual Developer Mode

### Backend (FastAPI)
```bash
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

### Frontend (React + Vite Dev Server)
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` requests directly to `http://localhost:8000`.

### Alternative Streamlit UI
```bash
streamlit run web_app.py
```
