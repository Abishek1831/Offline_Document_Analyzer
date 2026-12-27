import html
import os
import re
import json
import time
import queue
import threading
import requests
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from docx import Document as DocxDocument
from sentence_transformers import SentenceTransformer
from openpyxl import load_workbook

# ----------------------------
# CONFIG
# ----------------------------
APP_TITLE = "SecondBrain"
INDEX_DIR = Path("local_index")
INDEX_DIR.mkdir(exist_ok=True)

INDEX_META_FILE = INDEX_DIR / "chunks.json"
INDEX_EMB_FILE  = INDEX_DIR / "embeddings.npy"
INDEX_FOLDERS_FILE = INDEX_DIR / "folders.json"

SUPPORTED_EXTS = {".pdf", ".txt", ".docx", ".csv", ".xlsx"}
CHUNK_SIZE    = 700
CHUNK_OVERLAP = 100
TOP_K = 6

DEMO_USERNAME = os.getenv("DEMO_USERNAME", "admin")
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "1234")

OLLAMA_BASE = "http://localhost:11434"
DEFAULT_MODEL = "llama3"

# ----------------------------
# CUSTOM CSS  (GPT-like dark UI)
# ----------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background: #0d0d0d !important;
    color: #e8e8e8 !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #111111 !important;
    border-right: 1px solid #1e1e1e !important;
    min-width: 280px !important;
    max-width: 280px !important;
}
section[data-testid="stSidebar"] * {
    color: #c0c0c0 !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: #1a1a1a !important;
    color: #e0e0e0 !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
    width: 100% !important;
    font-size: 13px !important;
    font-family: 'Sora', sans-serif !important;
    padding: 8px 14px !important;
    transition: all 0.2s ease !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #212121 !important;
    border-color: #3a3a3a !important;
}

/* ── Main content area ── */
.main .block-container {
    padding: 0 !important;
}

/* ── Chat messages ── */
.chat-wrapper {
    display: flex;
    flex-direction: column;
    gap: 0;
    padding: 24px 0 120px 0;
    max-width: 780px;
    margin: 0 auto;
}

.msg-row {
    display: flex;
    padding: 18px 24px;
    gap: 16px;
    animation: fadeSlideIn 0.3s ease;
}
.msg-row.user-row {
    background: transparent;
}
.msg-row.bot-row {
    background: #141414;
    border-top: 1px solid #1c1c1c;
    border-bottom: 1px solid #1c1c1c;
}

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

.avatar {
    width: 34px;
    height: 34px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
    margin-top: 2px;
}
.avatar.user-av { background: #1e3a5f; }
.avatar.bot-av  { background: #1a3a2a; }

.msg-content {
    flex: 1;
    font-size: 15px;
    line-height: 1.75;
    color: #e0e0e0;
}
.msg-content strong { color: #a8d4a8; font-weight: 600; }
.msg-content code {
    background: #1e1e1e;
    border: 1px solid #2a2a2a;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    color: #7ec8a0;
}
.msg-content pre {
    background: #141414;
    border: 1px solid #232323;
    border-radius: 8px;
    padding: 14px 16px;
    overflow-x: auto;
    margin: 10px 0;
}
.msg-content pre code {
    background: none;
    border: none;
    padding: 0;
    font-size: 13px;
    color: #9ed5b8;
}

/* Source pills */
.source-pill {
    display: inline-block;
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 12px;
    color: #7ec8a0;
    margin: 4px 3px 0 0;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Input bar ── */
.input-bar-wrap {
    position: fixed;
    bottom: 0;
    left: 280px;
    right: 0;
    background: linear-gradient(transparent, #0d0d0d 30%);
    padding: 16px 0 20px;
    z-index: 100;
}
.input-bar-inner {
    max-width: 780px;
    margin: 0 auto;
    padding: 0 24px;
}

/* Override Streamlit text_input inside our bar */
.input-bar-inner .stTextInput > div > div > input {
    background: #161616 !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 12px !important;
    color: #e8e8e8 !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 15px !important;
    padding: 14px 18px !important;
    caret-color: #7ec8a0;
}
.input-bar-inner .stTextInput > div > div > input:focus {
    border-color: #3a5a3a !important;
    box-shadow: 0 0 0 3px rgba(126,200,160,0.08) !important;
}

/* ── Buttons (main area) ── */
.stButton > button {
    background: #1a2a1a !important;
    color: #7ec8a0 !important;
    border: 1px solid #2a3a2a !important;
    border-radius: 8px !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 14px !important;
    padding: 10px 22px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #1e321e !important;
    border-color: #3a6a3a !important;
    color: #a8d4a8 !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: #141414 !important;
    border: 1px solid #1e1e1e !important;
    border-radius: 10px !important;
    padding: 14px !important;
}
[data-testid="stMetric"] label { color: #666 !important; font-size: 11px !important; }
[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #7ec8a0 !important; font-size: 22px !important; }

/* ── Selectbox ── */
.stSelectbox > div > div {
    background: #141414 !important;
    border-color: #2a2a2a !important;
    border-radius: 8px !important;
    color: #e0e0e0 !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div { background: #7ec8a0 !important; }

/* ── Info / warning ── */
.stAlert {
    background: #131313 !important;
    border-color: #2a2a2a !important;
    border-radius: 10px !important;
    color: #999 !important;
    font-size: 13px !important;
}

/* ── Login card ── */
.login-card {
    max-width: 360px;
    margin: 80px auto 0;
    background: #111;
    border: 1px solid #1e1e1e;
    border-radius: 16px;
    padding: 36px 32px;
}
.login-card h2 {
    margin: 0 0 6px;
    font-size: 22px;
    font-weight: 600;
    color: #e8e8e8;
}
.login-card p {
    color: #555;
    font-size: 13px;
    margin-bottom: 24px;
}

/* ── Top bar ── */
.top-bar {
    position: sticky;
    top: 0;
    background: #0d0d0d;
    border-bottom: 1px solid #1a1a1a;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    gap: 12px;
    z-index: 50;
}
.top-bar-title {
    font-size: 16px;
    font-weight: 600;
    color: #e0e0e0;
}
.top-bar-badge {
    background: #1a3a2a;
    color: #7ec8a0;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Spinner dots ── */
.typing-dots span {
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #7ec8a0;
    margin: 0 2px;
    animation: blink 1.2s infinite;
}
.typing-dots span:nth-child(2) { animation-delay: 0.2s; }
.typing-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes blink {
    0%, 80%, 100% { opacity: 0.2; transform: scale(0.8); }
    40%           { opacity: 1;   transform: scale(1); }
}

/* ── Folder list ── */
.folder-item {
    background: #161616;
    border: 1px solid #1e1e1e;
    border-radius: 8px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 12px;
    color: #888;
    font-family: 'JetBrains Mono', monospace;
    word-break: break-all;
}
.folder-item::before { content: "📁 "; }

/* ── Divider ── */
hr { border-color: #1a1a1a !important; }

/* Sidebar header */
.sidebar-logo {
    font-size: 20px;
    font-weight: 600;
    color: #7ec8a0 !important;
    margin-bottom: 4px;
}
.sidebar-sub {
    font-size: 11px;
    color: #444 !important;
    margin-bottom: 20px;
}
</style>
"""

# ----------------------------
# HELPERS  (file reading)
# ----------------------------
@st.cache_resource
def get_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def cosine_sim(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a_norm = np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    b_norm = np.linalg.norm(b) + 1e-9
    return (a @ b) / (a_norm[:, 0] * b_norm)

def read_pdf(path):
    reader = PdfReader(str(path))
    return "\n".join(p.extract_text() or "" for p in reader.pages).strip()

def read_txt(path):
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=enc, errors="ignore")
        except Exception:
            pass
    return ""

def read_docx(path):
    doc = DocxDocument(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

def read_csv(path):
    return pd.read_csv(path).to_csv(index=False)

def read_xlsx(path):
    wb = load_workbook(path, data_only=True)
    lines = []
    for ws in wb.worksheets:
        lines.append(f"Sheet: {ws.title}")
        for row in ws.iter_rows(values_only=True):
            vals = ["" if v is None else str(v) for v in row]
            if any(v.strip() for v in vals):
                lines.append(",".join(vals))
    return "\n".join(lines)

def extract_text(path):
    ext = path.suffix.lower()
    try:
        return {
            ".pdf":  read_pdf,
            ".txt":  read_txt,
            ".docx": read_docx,
            ".csv":  read_csv,
            ".xlsx": read_xlsx,
        }.get(ext, lambda p: "")(path)
    except Exception:
        return ""

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def scan_files(folders):
    files = []
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        for root, _, names in os.walk(folder):
            for name in names:
                p = Path(root) / name
                if p.suffix.lower() in SUPPORTED_EXTS:
                    files.append(p)
    return files

def save_index(chunks, embeddings, folders):
    with open(INDEX_META_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    np.save(INDEX_EMB_FILE, embeddings)
    with open(INDEX_FOLDERS_FILE, "w", encoding="utf-8") as f:
        json.dump(folders, f, indent=2)

def load_index():
    if not INDEX_META_FILE.exists() or not INDEX_EMB_FILE.exists():
        return [], None, []
    with open(INDEX_META_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(INDEX_EMB_FILE)
    folders = []
    if INDEX_FOLDERS_FILE.exists():
        with open(INDEX_FOLDERS_FILE, "r", encoding="utf-8") as f:
            folders = json.load(f)
    return chunks, embeddings, folders

def build_index(folders, progress_callback=None):
    model = get_model()
    files = scan_files(folders)
    chunk_records = []
    total = max(len(files), 1)
    for i, path in enumerate(files, start=1):
        if progress_callback:
            progress_callback(i / total, f"Reading {path.name} …")
        text = extract_text(path)
        if not text.strip():
            continue
        for j, chunk in enumerate(chunk_text(text)):
            chunk_records.append({
                "file_name": path.name,
                "file_path": str(path),
                "ext": path.suffix.lower(),
                "chunk_id": j,
                "text": chunk
            })
    if not chunk_records:
        return [], np.array([]), files
    if progress_callback:
        progress_callback(0.95, "Embedding …")
    embeddings = model.encode(
        [c["text"] for c in chunk_records],
        show_progress_bar=False,
        convert_to_numpy=True
    )
    if progress_callback:
        progress_callback(1.0, "Done ✓")
    return chunk_records, embeddings, files

def choose_folder():
    try:
        from tkinter import Tk, filedialog
    except ImportError:
        return ""
    q = queue.Queue()
    def _pick():
        root = Tk(); root.withdraw()
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory()
        root.destroy(); q.put(folder)
    t = threading.Thread(target=_pick); t.start(); t.join()
    return q.get() if not q.empty() else ""

# ----------------------------
# SEMANTIC SEARCH
# ----------------------------
def semantic_search(query, chunk_records, embeddings, top_k=TOP_K, file_filter=None):
    if embeddings is None or not chunk_records:
        return []
    model  = get_model()
    q_emb  = model.encode([query], convert_to_numpy=True)[0]
    indices = list(range(len(chunk_records)))
    if file_filter:
        indices = [i for i, r in enumerate(chunk_records) if r["file_name"] == file_filter]
        if not indices:
            return []
    sub_emb = embeddings[indices]
    sims    = cosine_sim(sub_emb, q_emb)
    top_idx = np.argsort(-sims)[:top_k]
    results = []
    for ridx in top_idx:
        real_idx = indices[ridx]
        rec = chunk_records[real_idx].copy()
        rec["score"] = float(sims[ridx])
        results.append(rec)
    return results

def best_files_by_name(query, chunk_records, top_n=5):
    q = query.lower()
    scores = {}
    for rec in chunk_records:
        name = rec["file_name"].lower()
        score = 10 if q in name else 0
        for word in q.split():
            if word in name:
                score += 2
        scores[rec["file_path"]] = max(scores.get(rec["file_path"], 0), score)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

def file_intent(query):
    q = query.lower()
    keys = ["give file", "find file", "open file", "show file", "give me my",
            "resume file", "invoice file", "result file", "marksheet file"]
    return any(k in q for k in keys) or ("file" in q and len(q.split()) <= 6)

# ----------------------------
# OLLAMA HELPERS
# ----------------------------
def get_ollama_models():
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        if r.ok:
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []

def ollama_chat(prompt, model=DEFAULT_MODEL, stream=False):
    try:
        r = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=120
        )
        if r.ok:
            return r.json().get("response", "").strip()
        return f"[Ollama error {r.status_code}]"
    except requests.exceptions.ConnectionError:
        return "⚠️ **Ollama not running.** Start it with `ollama serve` in your terminal."
    except Exception as e:
        return f"⚠️ Error: {e}"

# ----------------------------
# LLM ANSWER GENERATION
# ----------------------------
def build_rag_prompt(query, results):
    ctx_parts = []
    for i, r in enumerate(results, 1):
        ctx_parts.append(
            f"[Source {i}: {r['file_name']}]\n{r['text'][:600]}"
        )
    context = "\n\n---\n\n".join(ctx_parts)
    return f"""You are SecondBrain, a helpful personal file assistant. Use ONLY the provided document excerpts to answer the question. Be clear, concise, and conversational — like ChatGPT. If the context doesn't contain enough info, say so honestly.

=== DOCUMENT EXCERPTS ===
{context}

=== USER QUESTION ===
{query}

=== YOUR ANSWER ===
Provide a clear, helpful answer based strictly on the excerpts above. Use bullet points or short paragraphs where appropriate. Cite the source file name inline like (from filename.pdf).
"""

def generate_answer(query, results, model):
    if not results:
        return "I couldn't find any relevant information in your indexed files. Try rebuilding the index or rephrasing your question."
    prompt = build_rag_prompt(query, results)
    return ollama_chat(prompt, model)

def generate_file_answer(query, name_hits, sem_hits, model):
    files = list({p for p, _ in name_hits} | {r["file_path"] for r in sem_hits})[:5]
    names = [Path(f).name for f in files]
    prompt = f"""You are SecondBrain, a file-finding assistant. The user asked: "{query}"

I found these files in their local index:
{chr(10).join(f"- {n}" for n in names)}

Reply in 1-2 short sentences confirming what was found, listing the filenames naturally. Be brief and friendly.
"""
    return ollama_chat(prompt, model)

# ----------------------------
# SESSION INIT
# ----------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def init_state():
    defaults = {
        "logged_in": False,
        "folders": [],
        "chunks": [],
        "embeddings": None,
        "messages": [],        # [{role, content, sources}]
        "ollama_model": DEFAULT_MODEL,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "chunks" in st.session_state and not st.session_state.chunks:
        c, e, f = load_index()
        st.session_state.chunks = c
        st.session_state.embeddings = e
        if f:
            st.session_state.folders = f

init_state()

# ----------------------------
# LOGIN SCREEN
# ----------------------------
if not st.session_state.logged_in:
    st.markdown("""
    <div class='login-card'>
        <h2>🧠 SecondBrain</h2>
        <p>Your offline AI file assistant powered by Ollama</p>
    </div>
    """, unsafe_allow_html=True)

    col = st.columns([1, 1.2, 1])[1]
    with col:
        u = st.text_input("Username", placeholder="admin")
        p = st.text_input("Password", type="password", placeholder="••••")
        if st.button("Sign In →", use_container_width=True):
            if u == DEMO_USERNAME and p == DEMO_PASSWORD:
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid credentials")
    st.stop()

# ----------------------------
# SIDEBAR
# ----------------------------
with st.sidebar:
    st.markdown("<div class='sidebar-logo'>🧠 SecondBrain</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-sub'>Offline AI · Powered by Ollama</div>", unsafe_allow_html=True)

    st.divider()

    # Model selector
    models = get_ollama_models()
    if models:
        chosen_model = st.selectbox("🤖 Ollama Model", models,
            index=models.index(st.session_state.ollama_model)
                  if st.session_state.ollama_model in models else 0)
        st.session_state.ollama_model = chosen_model
    else:
        st.warning("Ollama offline · run `ollama serve`")
        st.session_state.ollama_model = DEFAULT_MODEL

    st.divider()

    # Folders
    st.markdown("**📂 Authorized Folders**")
    if st.button("+ Add Folder", use_container_width=True):
        folder = choose_folder()
        if folder and folder not in st.session_state.folders:
            st.session_state.folders.append(folder)
            st.success(f"Added!")

    for f in st.session_state.folders:
        st.markdown(f"<div class='folder-item'>{Path(f).name}</div>", unsafe_allow_html=True)

    st.divider()

    # Index controls
    st.markdown("**⚡ Index**")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Build", use_container_width=True):
            if not st.session_state.folders:
                st.warning("Add a folder first")
            else:
                prog   = st.progress(0)
                status = st.empty()
                def upd(p, msg):
                    prog.progress(min(max(p, 0.0), 1.0))
                    status.caption(msg)
                chunks, emb, files = build_index(st.session_state.folders, upd)
                st.session_state.chunks    = chunks
                st.session_state.embeddings = emb
                save_index(chunks, emb, st.session_state.folders)
                status.success(f"✓ {len(files)} files · {len(chunks)} chunks")
    with col2:
        if st.button("Clear", use_container_width=True):
            for fp in [INDEX_META_FILE, INDEX_EMB_FILE, INDEX_FOLDERS_FILE]:
                if fp.exists(): fp.unlink()
            st.session_state.chunks    = []
            st.session_state.embeddings = None
            st.session_state.folders   = []
            st.session_state.messages  = []
            st.rerun()

    st.divider()

    # Stats
    chunks      = st.session_state.chunks
    unique_files = sorted({r["file_name"] for r in chunks})
    c1, c2 = st.columns(2)
    c1.metric("Files", len(unique_files))
    c2.metric("Chunks", len(chunks))

    # File filter
    st.markdown("**🔍 Search Scope**")
    file_filter_sel = st.selectbox(
        "Scope",
        ["All Files"] + unique_files if unique_files else ["All Files"],
        label_visibility="collapsed"
    )
    file_filter = None if file_filter_sel == "All Files" else file_filter_sel

    st.divider()
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------------------
# MAIN CHAT AREA
# ----------------------------
chunks    = st.session_state.chunks
embeddings = st.session_state.embeddings
model_name = st.session_state.ollama_model

# Top bar
indexed_label = f"{len(unique_files)} files indexed" if unique_files else "No index"
st.markdown(f"""
<div class='top-bar'>
    <span class='top-bar-title'>🧠 SecondBrain</span>
    <span class='top-bar-badge'>{model_name}</span>
    <span class='top-bar-badge'>{indexed_label}</span>
</div>
""", unsafe_allow_html=True)

# Welcome if empty
if not st.session_state.messages:
    st.markdown("""
    <div style='max-width:680px; margin: 60px auto 0; padding: 0 24px; text-align:center;'>
        <div style='font-size:42px; margin-bottom:16px;'>🧠</div>
        <h2 style='color:#e0e0e0; font-weight:600; margin-bottom:10px;'>SecondBrain</h2>
        <p style='color:#555; font-size:15px; line-height:1.7;'>
            Your offline AI assistant. Index your local files on the left,<br>
            then ask anything about them — powered by Ollama.
        </p>
        <div style='margin-top:32px; display:flex; flex-wrap:wrap; gap:10px; justify-content:center;'>
            <div style='background:#141414;border:1px solid #222;border-radius:10px;padding:12px 18px;font-size:13px;color:#666;'>
                💬 "Summarize my project proposal"
            </div>
            <div style='background:#141414;border:1px solid #222;border-radius:10px;padding:12px 18px;font-size:13px;color:#666;'>
                📄 "Find my resume file"
            </div>
            <div style='background:#141414;border:1px solid #222;border-radius:10px;padding:12px 18px;font-size:13px;color:#666;'>
                📊 "What are the Q3 sales figures?"
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Render chat history
for msg in st.session_state.messages:
    role    = msg["role"]
    content = msg["content"]
    sources = msg.get("sources", [])

    if role == "user":
        st.markdown(f"""
        <div class='msg-row user-row'>
            <div class='avatar user-av'>👤</div>
            <div class='msg-content'>{html.escape(content)}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        source_pills = ""
        if sources:
            source_pills = "<div style='margin-top:12px;'>" + \
                "".join(f"<span class='source-pill'>📄 {html.escape(str(s))}</span>" for s in sources) + \
                "</div>"
        st.markdown(f"""
        <div class='msg-row bot-row'>
            <div class='avatar bot-av'>🧠</div>
            <div class='msg-content'>{html.escape(content)}{source_pills}</div>
        </div>
        """, unsafe_allow_html=True)

# ----------------------------
# INPUT BAR
# ----------------------------
st.markdown("<div class='input-bar-wrap'><div class='input-bar-inner'>", unsafe_allow_html=True)

with st.container():
    col_inp, col_btn = st.columns([10, 1])
    with col_inp:
        user_query = st.text_input(
            "msg",
            placeholder="Ask anything about your files …",
            label_visibility="collapsed",
            key="chat_input"
        )
    with col_btn:
        send = st.button("➤", help="Send")

st.markdown("</div></div>", unsafe_allow_html=True)

# ----------------------------
# PROCESS QUERY
# ----------------------------
if (send or user_query) and user_query.strip():
    query = user_query.strip()
    st.session_state.messages.append({"role": "user", "content": query})

    if not chunks:
        reply = "⚠️ No index found. Please add a folder and click **Build** in the sidebar first."
        st.session_state.messages.append({"role": "assistant", "content": reply, "sources": []})
    else:
        with st.spinner(""):
            if file_intent(query):
                name_hits = best_files_by_name(query, chunks)
                sem_hits  = semantic_search(query, chunks, embeddings, top_k=5, file_filter=file_filter)
                reply     = generate_file_answer(query, name_hits, sem_hits, model_name)

                all_paths  = list({p for p, _ in name_hits} | {r["file_path"] for r in sem_hits})
                source_names = [Path(p).name for p in all_paths[:5]]

                if not name_hits and not sem_hits:
                    reply = "I couldn't find any matching files. Try rephrasing or rebuilding the index."
                    source_names = []
            else:
                results      = semantic_search(query, chunks, embeddings, top_k=TOP_K, file_filter=file_filter)
                reply        = generate_answer(query, results, model_name)
                source_names = list({r["file_name"] for r in results})

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "sources": source_names
        })

    st.rerun()