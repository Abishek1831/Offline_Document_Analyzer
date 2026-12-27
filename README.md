# SecondBrain — Offline Document Analyzer (Obsidian Neural Edition)

**Live Demo (Interactive Preview):** [https://offline-analyzer.vercel.app/](https://offline-analyzer.vercel.app/)

An offline AI document intelligence workspace powered by **React + TypeScript + Tailwind CSS**, **FastAPI**, **ChromaDB**, **Ollama**, and `sentence-transformers/all-MiniLM-L6-v2` embeddings. Everything runs locally on your machine — no cloud API or paid keys required.

---

## Quick Start for Users (One-Click on Windows)

You do **not** need to open multiple terminals or run commands every time. Use the included **`setup.bat`** and **`start.bat`** files in the root folder of this repository.

### Step 1: Download the Project
- Click the green **`Code`** button on GitHub → **`Download ZIP`**, then extract it to any folder on your PC.
- Or clone with Git:
  ```bash
  git clone https://github.com/Abishek1831/Offline_Document_Analyzer.git
  ```

### Step 2: Install Ollama *(One Time Only)*
1. Download and install [Ollama](https://ollama.com/).
2. Open a terminal once and pull the default model:
   ```bash
   ollama pull gemma3:1b
   ```

### Step 3: Run First-Time Setup *(One Time Only)*
Open the project folder and **double-click `setup.bat`**.
It automatically:
- Creates the Python virtual environment (`.venv`)
- Installs all Python dependencies (`requirements.txt`)
- Installs all React frontend packages (`frontend/`)
- Builds the production frontend bundle (`frontend/dist`)

*(Prerequisites for `setup.bat`: Python 3.10+ and Node.js 18+ installed in PATH.)*

### Step 4: Launch SecondBrain Anytime *(One Click)*
**Double-click `start.bat`** inside the project folder.
It automatically:
1. Starts **Ollama** in the background (if it isn't already running)
2. Starts the **FastAPI** server serving both the API and the React UI on a single port (**`http://127.0.0.1:8000`**)
3. Opens your default web browser straight to the **SecondBrain Intro Page**

> **To stop the app:** Press `Ctrl+C` or close the launcher terminal window.

### Desktop Shortcut Tip
So you never have to open the project folder again:
1. Right-click **`start.bat`**
2. Click **Send to → Desktop (create shortcut)** *(on Windows 11: click **Show more options** first)*
3. Rename the shortcut to **`SecondBrain`**

Double-click it from your Desktop anytime to launch!

---

## Features

- **Intro Landing Page**: Opens with the custom SecondBrain SVG logo, live Ollama connection status, and indexed document count before entering the workspace.
- **Chat Workspace**:
  - Structured prompt & answer cards with full GFM Markdown rendering
  - Live SSE token streaming from local Ollama models
  - **`@` Multi-Document Mention Popup**: Type `@` (or click the `@` button) to select **one or multiple documents** directly above the chat input to query or compare together
  - Response style presets: **Precise / Balanced / Creative**
  - Persistent date-grouped conversations with search, pin/unpin, inline rename, delete, thumbs up/down feedback, one-click copy, regenerate, and Markdown export
- **Documents Library**:
  - Drag-and-drop multi-file uploader (**PDF, TXT, DOCX, CSV, XLSX**)
  - Document cards with **Chat / Summary / Inspect** actions
  - Built-in **Chunk & Table Inspector**
- **Analytics & Insights**:
  - Workspace KPIs, chunks-per-document distribution bars, Ollama health monitor, and bulk export of all conversations as JSON

---

## Project Structure

```text
Offline_Document_Analyzer/
├── setup.bat          # One-time Windows installer
├── start.bat          # One-click Windows launcher
├── backend/
│   └── main.py        # FastAPI API + SSE streaming + serves frontend/dist
├── frontend/
│   ├── public/logo.svg
│   └── src/
│       ├── App.tsx
│       ├── api.ts
│       ├── types.ts
│       └── components/IntroPage.tsx
├── web_app.py         # Alternative Streamlit UI (Obsidian Neural)
├── app.py             # Legacy Streamlit prototype
└── requirements.txt
```

---

## Manual Developer Mode

If you want to edit the frontend with live hot-reload:

```bash
# Terminal 1 — FastAPI backend
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — React + Vite dev server
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` requests directly to `http://localhost:8000`.

### Alternative Streamlit UI
```bash
streamlit run web_app.py
```
