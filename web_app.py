"""
Second Brain v3 — Full GPT-style Offline AI
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ Persistent conversation history (like GPT sidebar)
✅ Auto-titled conversations
✅ Model selector from Ollama
✅ Copy message button
✅ Regenerate last response
✅ Export chat as Markdown
✅ Timestamps on every message
✅ Thinking animation before response
✅ @filename mention in query to filter
✅ Thumbs up/down feedback
✅ All RAG + Table + Summary features
"""
import html, io, re, warnings, requests, json, uuid
import pandas as pd
import pdfplumber
import streamlit as st
from pathlib import Path
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR        = "./second_brain_db"
CONVERSATIONS_DIR = Path("./conversations")
CONVERSATIONS_DIR.mkdir(exist_ok=True)
DEFAULT_MODEL = "gemma3:1b"
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_BASE   = "http://localhost:11434"
OLLAMA_GEN    = f"{OLLAMA_BASE}/api/generate"
OLLAMA_CHAT   = f"{OLLAMA_BASE}/api/chat"
OLLAMA_TAGS   = f"{OLLAMA_BASE}/api/tags"
K_CHUNKS      = 6


# ══════════════════════════════════════════════
#  CONVERSATION MANAGEMENT
# ══════════════════════════════════════════════
def list_conversations() -> list:
    convs = []
    for f in sorted(CONVERSATIONS_DIR.glob("*.json"),
                    key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(f.read_text())
            convs.append({
                "id":        f.stem,
                "title":     data.get("title", "New Chat"),
                "created":   data.get("created", ""),
                "msg_count": len([m for m in data.get("messages", [])
                                  if m.get("role") == "user"]),
            })
        except Exception:
            pass
    return convs


def load_conversation(conv_id: str) -> dict | None:
    f = CONVERSATIONS_DIR / f"{conv_id}.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except Exception:
        return None


def save_conversation(conv_id: str, data: dict):
    f = CONVERSATIONS_DIR / f"{conv_id}.json"
    f.write_text(json.dumps(data, indent=2, default=str))


def delete_conversation(conv_id: str):
    f = CONVERSATIONS_DIR / f"{conv_id}.json"
    if f.exists():
        f.unlink()


def new_conversation() -> str:
    conv_id = str(uuid.uuid4())[:8]
    data = {
        "id":            conv_id,
        "title":         "New Chat",
        "created":       datetime.now().isoformat(),
        "messages":      [],
        "source_filter": None,
    }
    save_conversation(conv_id, data)
    return conv_id


def auto_title(text: str) -> str:
    words = text.strip().split()[:7]
    title = " ".join(words)
    return (title[:48] + "…") if len(title) > 48 else title


def group_by_date(convs: list) -> dict:
    now, today = datetime.now(), datetime.now().date()
    yest = today - timedelta(days=1)
    week = today - timedelta(days=7)
    groups: dict = {"Today": [], "Yesterday": [], "Last 7 Days": [], "Older": []}
    for c in convs:
        try:
            dt = datetime.fromisoformat(c["created"]).date()
        except Exception:
            dt = today
        if dt == today:
            groups["Today"].append(c)
        elif dt == yest:
            groups["Yesterday"].append(c)
        elif dt >= week:
            groups["Last 7 Days"].append(c)
        else:
            groups["Older"].append(c)
    return {k: v for k, v in groups.items() if v}


# ══════════════════════════════════════════════
#  OLLAMA
# ══════════════════════════════════════════════
@st.cache_data(ttl=30)
def get_ollama_models() -> list:
    try:
        r = requests.get(OLLAMA_TAGS, timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        return models if models else [DEFAULT_MODEL]
    except Exception:
        return [DEFAULT_MODEL]


def ask_ollama(prompt: str, model: str) -> str:
    # Stream token-by-token and collect — faster first-token than stream=False
    collected = []
    try:
        with requests.post(OLLAMA_GEN, json={
            "model": model, "prompt": prompt, "stream": True,
            "options": {
                    "temperature": 0.5,
                "num_ctx": 4096,
                "num_predict": 1024,   # enough for full content
                "num_thread": 4,       # ↑ more CPU threads
                "top_k": 20,           # tighter sampling → faster
                "top_p": 0.8,
                "repeat_penalty": 1.1,
            },
        }, stream=True, timeout=120) as resp:
            for line in resp.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line)
                        tok = chunk.get("response", "")
                        if tok:
                            collected.append(tok)
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        return "".join(collected).strip() or "⚠️ Empty response."
    except requests.exceptions.ConnectionError:
        return "❌ Ollama not running! Open terminal → `ollama serve`"
    except Exception as e:
        return f"❌ Error: {e}"


def stream_ollama(system: str, history: list, user_msg: str, model: str, num_predict: int = 1024):
    """Token streaming generator via Ollama /api/chat — instructions in user prompt for small model compatibility."""
    msgs = []
    for h in history[-6:]:
        msgs.append({"role": h["role"], "content": h["content"]})
    full_prompt = f"{system}\n\n{user_msg}" if system else user_msg
    msgs.append({"role": "user", "content": full_prompt})
    try:
        with requests.post(
            OLLAMA_CHAT,
            json={"model": model, "messages": msgs, "stream": True,
                  "options": {
                      "temperature": 0.5,
                      "num_ctx": 4096,
                      "num_predict": num_predict,
                      "num_thread": 4,
                      "top_k": 20,
                      "top_p": 0.8,
                      "repeat_penalty": 1.1,
                  }},
            stream=True, timeout=120,
        ) as resp:
            for line in resp.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line)
                        tok   = chunk.get("message", {}).get("content", "")
                        if tok:
                            yield tok
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
    except requests.exceptions.ConnectionError:
        yield "❌ Ollama not running! Open terminal → `ollama serve`"
    except Exception as e:
        yield f"❌ Error: {e}"


# ══════════════════════════════════════════════
#  PDF EXTRACTION
# ══════════════════════════════════════════════
def extract_text_docs(pdf_path: str, source: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "],
    )
    docs = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for pg, page in enumerate(pdf.pages):
                txt = (page.extract_text() or "").replace('\x00', '').strip()
                if txt:
                    docs.append(Document(
                        page_content=txt,
                        metadata={"source": source, "page": pg, "doc_type": "text"}
                    ))
    except Exception as e:
        st.warning(f"Text extraction: {e}")
    if docs:
        chunks = splitter.split_documents(docs)
        for c in chunks:
            c.metadata.update({"source": source, "doc_type": "text"})
        return chunks
    return []


def extract_table_docs(pdf_path: str, source: str) -> list:
    docs = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for pg, page in enumerate(pdf.pages):
                for table in (page.extract_tables() or []):
                    if not table or len(table) < 2:
                        continue
                    try:
                        header = [str(h or f"col{i}").strip() for i, h in enumerate(table[0])]
                        rows   = [[str(c or "").strip() for c in row] for row in table[1:]]
                        df = pd.DataFrame(rows, columns=header)
                        df.dropna(how="all", inplace=True)
                        for col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="ignore")
                        csv = df.to_csv(index=False)
                    except Exception:
                        csv = "\n".join(",".join(str(c) for c in r) for r in table)
                    docs.append(Document(
                        page_content=csv,
                        metadata={"source": source, "page": pg, "doc_type": "table"}
                    ))
    except Exception as e:
        st.warning(f"Table extraction: {e}")
    return docs


def get_full_text(pdf_path: str) -> str:
    try:
        with pdfplumber.open(pdf_path) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages).replace('\x00', '').strip()
    except Exception:
        return ""


# ══════════════════════════════════════════════
#  VECTOR STORE
# ══════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

@st.cache_resource(show_spinner=False)
def load_db():
    return Chroma(
        collection_name="second_brain",
        embedding_function=load_embeddings(),
        persist_directory=CHROMA_DIR,
    )

def get_all_sources(db) -> list:
    try:
        r = db.get(include=["metadatas"])
        return sorted({m["source"] for m in (r.get("metadatas") or []) if m and m.get("source")})
    except Exception:
        return []

def get_source_stats(db, source: str) -> dict:
    try:
        r = db.get(where={"source": {"$eq": source}}, include=["metadatas"])
        metas = r.get("metadatas") or []
        return {"text":   sum(1 for m in metas if m.get("doc_type") == "text"),
                "tables": sum(1 for m in metas if m.get("doc_type") == "table"),
                "total":  len(metas)}
    except Exception:
        return {"text": 0, "tables": 0, "total": 0}

def ingest_pdf(pdf_path: str, db) -> dict:
    source = Path(pdf_path).name
    if source in get_all_sources(db):
        return {"status": "exists", "source": source, **get_source_stats(db, source)}
    t = extract_text_docs(pdf_path, source)
    tb = extract_table_docs(pdf_path, source)
    all_docs = t + tb
    if not all_docs:
        return {"status": "empty", "source": source, "text": 0, "tables": 0, "total": 0}
    db.add_documents(all_docs)
    return {"status": "ok", "source": source,
            "text": len(t), "tables": len(tb), "total": len(all_docs)}

def delete_source(db, source: str) -> bool:
    try:
        r = db.get(where={"source": {"$eq": source}}, include=["metadatas"])
        ids = r.get("ids") or []
        if ids:
            db.delete(ids=ids)
        return True
    except Exception as e:
        st.error(f"Delete error: {e}")
        return False


# ══════════════════════════════════════════════
#  RETRIEVAL & ROUTING
# ══════════════════════════════════════════════
def retrieve_chunks(question: str, source_filter, db) -> list:
    try:
        sk = {"k": K_CHUNKS}
        if source_filter:
            sk["filter"] = {"source": {"$eq": source_filter}}
        return db.as_retriever(
            search_type="mmr",
            search_kwargs={**sk, "fetch_k": K_CHUNKS * 3, "lambda_mult": 0.7}
        ).invoke(question)
    except Exception:
        return []

def format_message_html(text: str) -> str:
    """Escape HTML and safely render basic Markdown (code blocks, inline code, bold, italic)."""
    safe = html.escape(text)
    code_blocks: list[str] = []

    def _stash_block(m):
        idx = len(code_blocks)
        code_blocks.append(f"<pre><code>{m.group(2)}</code></pre>")
        return f"\x00CODEBLOCK{idx}\x00"

    safe = re.sub(r"```([a-zA-Z0-9_+-]*)\n?(.*?)```", _stash_block, safe, flags=re.DOTALL)
    safe = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", safe)
    safe = re.sub(r"\*\*([^\*\n]+)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"(?<!\*)\*([^\*\n]+)\*(?!\*)", r"<em>\1</em>", safe)
    for idx, block in enumerate(code_blocks):
        safe = safe.replace(f"\x00CODEBLOCK{idx}\x00", block)
    return safe


def parse_at_mention(question: str, sources: list) -> tuple:
    """Extract @filename from question and return (clean_question, file_filter)."""
    match = re.search(r"@(\S+)", question)
    if match:
        mention = match.group(1).lower()
        for src in sources:
            if mention in src.lower():
                clean_q = question.replace(match.group(0), "").strip()
                return clean_q, src
    return question, None


def route_question(question: str, source_filter, db, history: list, model: str) -> dict:
    q_low = question.lower().strip()

    # Summarize
    if any(w in q_low for w in ["summarize","summary","overview","what is this",
                                  "about this","main topic","tell me about","explain this"]):
        srcs = get_all_sources(db)
        target = source_filter or st.session_state.get("last_pdf", "")
        pdf_path = ""
        if target and Path(target).exists():
            pdf_path = target
        elif target:
            candidate = Path("./knowledge_base") / target
            if candidate.exists():
                pdf_path = str(candidate)
        if not pdf_path and srcs:
            pdf_path = str(Path("./knowledge_base") / srcs[0])
        if pdf_path and Path(pdf_path).exists():
            text = get_full_text(pdf_path)[:6000]
            prompt = f"Give a detailed summary of this document.\n\nDocument:\n{text}\n\nDetailed Summary:"
            return {"mode": "direct", "label": "📝 Summary",
                    "answer": ask_ollama(prompt, model), "sources": []}

    # Full Content — show entire PDF text organized by page
    if any(w in q_low for w in ["full content","full pdf","entire document","whole document",
                                  "full text","all content","complete document","show everything",
                                  "two pages","both pages","full document","page 1 and page 2",
                                  "page 1 & page 2"]):
        srcs = get_all_sources(db)
        target = source_filter or st.session_state.get("last_pdf", "")
        pdf_path = ""
        if target and Path(target).exists():
            pdf_path = target
        elif target:
            candidate = Path("./knowledge_base") / target
            if candidate.exists():
                pdf_path = str(candidate)
        if not pdf_path and srcs:
            pdf_path = str(Path("./knowledge_base") / srcs[0])
        if pdf_path and Path(pdf_path).exists():
            text = get_full_text(pdf_path)
            return {"mode": "stream", "label": "📄 Full Content",
                    "system": f"Present the following document content organized clearly by pages. Do not summarize — show the actual content.\n\nDocument content:\n{text[:6000]}",
                    "user_msg": "Present the full document content by pages.",
                    "num_predict": 3072,
                    "sources": []}

    # Numerical / Table
    num_kws = ["above","below","more than","less than","greater","fewer","at least","at most",
               "over","under","scored","marks","grade","rank","highest","lowest","top","bottom",
               "count","average","total","pass","fail","list"]
    if any(w in q_low for w in num_kws) or re.search(r"\b\d+\b", question):
        try:
            where = ({"$and": [{"source": {"$eq": source_filter}}, {"doc_type": {"$eq": "table"}}]}
                     if source_filter else {"doc_type": {"$eq": "table"}})
            r     = db.get(where=where, include=["documents", "metadatas"])
            tdocs = [Document(page_content=d, metadata=m)
                     for d, m in zip(r.get("documents", []), r.get("metadatas", []))]
        except Exception:
            tdocs = []
        if tdocs:
            # Convert CSV tables to clean readable format for the LLM
            table_lines = []
            used_tdocs = []
            total_len = 0
            for d in tdocs[:5]:
                block_lines = []
                try:
                    df = pd.read_csv(io.StringIO(d.page_content))
                    src = d.metadata.get('source', '?')
                    pg = int(d.metadata.get('page', 0)) + 1
                    block_lines.append(f"[{src} p.{pg}]")
                    for _, row in df.iterrows():
                        parts = [f"{col}: {row[col]}" for col in df.columns]
                        block_lines.append(" | ".join(parts))
                except Exception:
                    block_lines.append(d.page_content[:2000])
                block = "\n".join(block_lines)
                if total_len + len(block) > 6000 and used_tdocs:
                    break
                table_lines.append(block)
                used_tdocs.append(d)
                total_len += len(block)
            csv_ctx = "\n\n".join(table_lines)
            return {"mode": "stream", "label": "📋 Table Analysis",
                    "system": f"You are a data analyst. Use the table data below to answer accurately. Identify the correct column based on the question and filter properly.\n\nTable data:\n{csv_ctx}",
                    "user_msg": question, "sources": used_tdocs[:3]}

    # RAG — top 3 chunks, 350 chars each for speed
    chunks = retrieve_chunks(question, source_filter, db)
    if not chunks:
        return {"mode": "stream", "label": "💬 Chat",
                "system": "You are a helpful AI assistant. Answer any question naturally and thoroughly.",
                "user_msg": question, "sources": []}

    context = "\n---\n".join(
        f"[{d.metadata.get('source','')} p.{int(d.metadata.get('page',0))+1}]\n{d.page_content[:600]}"
        for d in chunks[:3]
    )
    return {"mode": "stream", "label": "🔍 RAG",
            "system": (
                "You are a helpful AI assistant. Use the context below to answer when relevant, "
                "but you can also use your own knowledge. Provide detailed, thorough answers."
                f"\n\nRelevant context:\n{context}"
            ),
            "user_msg": question, "sources": chunks[:3]}


# ══════════════════════════════════════════════
#  EXPORT CHAT
# ══════════════════════════════════════════════
def export_chat_md(messages: list, title: str) -> str:
    lines = [f"# {title}\n", f"*Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n\n---\n"]
    for m in messages:
        role    = "**You**" if m["role"] == "user" else "**🧠 Second Brain**"
        ts      = m.get("timestamp", "")
        label   = f" `{m['label']}`" if m.get("label") else ""
        ts_line = f" · {ts}" if ts else ""
        lines.append(f"\n{role}{label}{ts_line}\n\n{m['content']}\n")
    return "\n".join(lines)


# ══════════════════════════════════════════════
#  PAGE CONFIG & CSS
# ══════════════════════════════════════════════
st.set_page_config(page_title="Second Brain", page_icon="🧠", layout="wide")


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ════════════════════════════════════════
   DESIGN TOKENS — Quiet Study
   A calm reading-room palette: warm paper background,
   ink text, and a single restrained amber-clay accent
   used only for focus states and the active route badge.
   ════════════════════════════════════════ */
:root {
  /* Backgrounds */
  --bg-app:        #f5f7fb;
  --bg-sidebar:    #f9fafc;
  --bg-chat:       #f5f7fb;
  --bg-card:       #ffffff;
  --bg-input:      #ffffff;
  --bg-elevated:   #ffffff;
  --bg-glass:      rgba(255,255,255,0.78);

  /* Bubbles */
  --bubble-user:        #3157d5;
  --bubble-user-text:   #ffffff;
  --bubble-ai:          #ffffff;
  --bubble-ai-border:   #e6eaf2;

  /* Borders */
  --border:        #e6eaf2;
  --border-mid:    #d8deea;
  --border-bright: #c7cede;
  --border-focus:  #3157d5;
  --border-glow:   #3157d5;

  /* Accent — clay/terracotta, used sparingly */
  --accent:        #3157d5;
  --accent-light:  #6f8df0;
  --teal:          #14b8a6;
  --accent-dim:    rgba(49,87,213,0.08);
  --accent-glow:   rgba(49,87,213,0.16);
  --shadow-glow:   0 0 0 3px rgba(49,87,213,0.10);
  --shadow-glow-lg: 0 8px 28px rgba(49,87,213,0.12);

  /* Text */
  --text-primary:   #172033;
  --text-secondary: #667085;
  --text-muted:     #98a2b3;
  --text-user:      #ffffff;
  --text-ai:        #172033;

  /* Fonts */
  --font-sans:    'Inter', sans-serif;
  --font-display: 'Source Serif 4', 'Inter', serif;
  --font-mono:    'JetBrains Mono', monospace;

  /* Shape */
  --radius:        10px;
  --radius-lg:     14px;
  --radius-xl:     20px;
  --radius-bubble: 16px;

  /* Shadows */
  --shadow-sm: 0 1px 2px rgba(31,28,23,0.05);
  --shadow:    0 2px 10px rgba(31,28,23,0.06);
}

/* ════ Force light mode ════ */
html { color-scheme: light only !important; }

/* ════ Reset & Base ════ */
html, body, [class*="css"] {
  font-family: var(--font-sans) !important;
  color: var(--text-primary) !important;
  background-color: var(--bg-app) !important;
}

.stApp { background-color: var(--bg-app) !important; }

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
  background-color: var(--bg-app) !important;
}

/* Native Streamlit header/toolbar — force to match app background */
header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] {
  background: var(--bg-app) !important;
  background-color: var(--bg-app) !important;
}
header[data-testid="stHeader"] { box-shadow: none !important; }

#MainMenu, footer { visibility: hidden !important; }
.stDeployButton { display: none !important; }

/* Constrain main content to a readable chat column */
.block-container {
  max-width: 840px !important;
  padding-top: 1.15rem !important;
  padding-bottom: 8rem !important;
  margin: 0 auto !important;
}

/* ════════════════════
   SIDEBAR
   ════════════════════ */
section[data-testid="stSidebar"] {
  background: var(--bg-sidebar) !important;
  border-right: 1px solid var(--border) !important;
  box-shadow: 12px 0 40px rgba(23,32,51,0.025) !important;
}
section[data-testid="stSidebar"] > div { padding: .75rem .55rem 1.2rem !important; }
section[data-testid="stSidebar"] * { color: var(--text-secondary) !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] .stButton > button {
  background: transparent !important;
  color: var(--text-secondary) !important;
  border: none !important;
  border-radius: 8px !important;
  text-align: left !important;
  font-size: .82rem !important;
  font-weight: 400 !important;
  padding: .45rem .7rem !important;
  transition: background .15s, color .15s !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: var(--accent-dim) !important;
  color: var(--accent) !important;
  transform: none !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[kind="primaryFormSubmit"] {
  background: var(--accent-dim) !important;
  color: var(--accent) !important;
  border: 1px solid var(--accent-glow) !important;
  font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  background: var(--accent-dim) !important;
  color: var(--accent) !important;
  border-color: var(--accent) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
section[data-testid="stSidebar"] .stButton > button[kind="primary"] div {
  color: var(--accent) !important;
}
section[data-testid="stSidebar"] hr {
  border-color: var(--border) !important;
  margin: .6rem 0 !important;
}
section[data-testid="stSidebar"]::-webkit-scrollbar { width: 3px; }
section[data-testid="stSidebar"]::-webkit-scrollbar-thumb {
  background: var(--border-mid); border-radius: 2px;
}

/* New Chat button — primary emphasis */
section[data-testid="stSidebar"] div[data-testid="stButton"]:has(button:contains("New Chat")) {}

/* ════════════════════
   TOP BAR
   ════════════════════ */
.topbar {
  display: flex;
  align-items: center;
  gap: .7rem;
  padding: .55rem .65rem .75rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: .85rem;
  border-radius: 12px 12px 0 0;
}
.topbar-left { display: flex; align-items: center; gap: .7rem; }
.topbar h1 {
  font-family: var(--font-display) !important;
  font-size: 1.18rem !important;
  font-weight: 600 !important;
  margin: 0 !important; padding: 0 !important;
  color: var(--text-primary) !important;
  -webkit-text-fill-color: var(--text-primary) !important;
  letter-spacing: -.01em;
}
.conv-title-bar {
  font-size: .7rem !important;
  color: var(--text-muted) !important;
  font-family: var(--font-mono) !important;
  margin-top: .15rem;
}

/* ════════════════════
   STATS ROW
   ════════════════════ */
.stats-row {
  display: flex; gap: .5rem; margin: 0 0 1rem;
}
.stat-box {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: .55rem .9rem;
  flex: 1; text-align: center;
  box-shadow: var(--shadow-sm);
  transition: box-shadow .2s, transform .2s, border-color .2s;
}
.stat-box:hover {
  box-shadow: var(--shadow);
  transform: translateY(-1px);
  border-color: var(--border-bright);
}
.stat-num {
  font-size: 1.2rem !important; font-weight: 700 !important;
  color: var(--text-primary) !important;
  font-family: var(--font-mono) !important;
  line-height: 1.2;
}
.stat-lbl {
  font-size: .6rem !important;
  color: var(--text-muted) !important;
  text-transform: uppercase; letter-spacing: .08em;
  margin-top: .1rem;
}

/* ════════════════════════════════════════════
   CHAT MESSAGES
   ════════════════════════════════════════════ */
.wa-row {
  display: flex;
  padding: .35rem 0;
  animation: msgIn .22s ease both;
  width: 100%;
}
@keyframes msgIn {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}
.wa-right { justify-content: flex-end; }
.wa-left  { justify-content: flex-start; }

.wa-bubble {
  max-width: 82%;
  padding: .7rem 1rem;
  font-size: .92rem;
  line-height: 1.62;
  position: relative;
  word-wrap: break-word;
  overflow-wrap: break-word;
}

.wa-user {
  background: var(--bubble-user);
  border-radius: var(--radius-bubble) var(--radius-bubble) 4px var(--radius-bubble);
  color: var(--bubble-user-text);
}

.wa-ai {
  background: var(--bubble-ai);
  border: 1px solid var(--bubble-ai-border);
  border-radius: 4px var(--radius-bubble) var(--radius-bubble) var(--radius-bubble);
  color: var(--text-ai);
  box-shadow: var(--shadow-sm);
  max-width: 100%;
}

.wa-text { margin: 0; white-space: pre-wrap; }
.wa-user .wa-meta { color: rgba(247,245,241,0.55) !important; text-align: right; }
.wa-meta {
  font-size: .62rem;
  color: var(--text-muted);
  text-align: right;
  margin-top: .35rem;
  font-family: var(--font-mono);
}
.wa-label {
  display: inline-flex;
  align-items: center;
  gap: .3rem;
  font-size: .62rem;
  font-weight: 600;
  color: var(--accent);
  text-transform: uppercase;
  letter-spacing: .06em;
  margin-bottom: .5rem;
  font-family: var(--font-mono);
}
.wa-src {
  display: flex;
  flex-wrap: wrap;
  gap: .35rem;
  margin-top: .6rem;
  padding-top: .6rem;
  border-top: 1px solid var(--border);
}
.wa-src .src-chip {
  display: inline-flex; align-items: center; gap: .3rem;
  background: var(--bg-app);
  border: 1px solid var(--border);
  color: var(--text-secondary) !important;
  font-family: var(--font-mono) !important;
  font-size: .65rem !important;
  padding: .22rem .55rem;
  border-radius: 8px;
}

.chat-area { padding: 0; }

[data-testid="chatAvatarIcon-user"] svg { fill: var(--accent) !important; }
[data-testid="chatAvatarIcon-assistant"] svg { fill: var(--teal) !important; }
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] {
  background: var(--bg-card) !important;
  border: 1.5px solid var(--border) !important;
  border-radius: 50% !important;
  flex-shrink: 0 !important;
}

/* ════════════════════
   CHAT INPUT — pinned, ChatGPT-style
   ════════════════════ */
[data-testid="stChatInput"] {
  background: var(--bg-input) !important;
  border: 1.5px solid var(--border-mid) !important;
  border-radius: var(--radius-xl) !important;
  box-shadow: var(--shadow) !important;
  transition: border-color .2s, box-shadow .2s !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--border-focus) !important;
  box-shadow: var(--shadow-glow-lg) !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--text-primary) !important;
  background: transparent !important;
  font-family: var(--font-sans) !important;
  font-size: .92rem !important;
  caret-color: var(--accent);
}
[data-testid="stChatInput"] textarea::placeholder {
  color: var(--text-muted) !important;
}
[data-testid="stChatInput"] button {
  background: var(--text-primary) !important;
  border-radius: 10px !important;
  transition: opacity .15s, transform .15s !important;
}
[data-testid="stChatInput"] button:hover {
  opacity: .82 !important;
  transform: scale(1.06) !important;
}
[data-testid="stChatInput"] button svg { fill: var(--bg-app) !important; }

/* Bottom container that holds chat input — keep it floating cleanly on app bg */
div[data-testid="stBottom"],
div[data-testid="stBottomBlockContainer"],
div[data-testid="stBottom"] > div {
  background: var(--bg-app) !important;
}
div[data-testid="stBottomBlockContainer"] {
  max-width: 840px !important;
  margin: 0 auto !important;
  padding-left: .75rem !important;
  padding-right: .75rem !important;
}

/* ════════════════════
   BUTTONS (global)
   ════════════════════ */
.stButton > button {
  background: var(--bg-card) !important;
  color: var(--text-secondary) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  font-family: var(--font-sans) !important;
  font-size: .8rem !important;
  font-weight: 500 !important;
  letter-spacing: .01em;
  transition: all .16s ease !important;
}
.stButton > button:hover {
  background: var(--accent-dim) !important;
  color: var(--accent) !important;
  border-color: var(--accent) !important;
  transform: translateY(-1px) !important;
  box-shadow: var(--shadow-sm) !important;
}

.stDownloadButton > button {
  background: var(--text-primary) !important;
  color: var(--bg-app) !important;
  border: none !important;
  border-radius: var(--radius) !important;
  font-weight: 600 !important;
}
.stDownloadButton > button:hover {
  opacity: .85 !important;
  transform: translateY(-1px) !important;
}

/* ════════════════════
   SELECTBOX & INPUTS
   ════════════════════ */
[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] > div > div > input {
  background: var(--bg-elevated) !important;
  border: 1px solid var(--border-bright) !important;
  border-radius: var(--radius) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-sans) !important;
}
[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stTextInput"] > div > div > input:focus {
  border-color: var(--border-focus) !important;
  box-shadow: var(--shadow-glow) !important;
}
[data-testid="stSelectbox"] svg { fill: var(--text-muted) !important; }

/* ════════════════════
   EXPANDER (Knowledge Base)
   ════════════════════ */
[data-testid="stExpander"] {
  background: var(--bg-elevated) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  overflow: hidden;
  transition: border-color .2s;
}
[data-testid="stExpander"]:hover { border-color: var(--border-bright) !important; }
[data-testid="stExpander"] summary { color: var(--text-secondary) !important; font-weight: 600; }
[data-testid="stExpander"] summary:hover { color: var(--accent) !important; }

[data-testid="stFileUploader"] {
  background: var(--bg-card) !important;
  border: 1.5px dashed var(--border-bright) !important;
  border-radius: var(--radius) !important;
  transition: border-color .2s, background .2s !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--accent) !important;
  background: var(--accent-dim) !important;
}

/* ════════════════════
   WELCOME SCREEN
   ════════════════════ */
.welcome {
  text-align: center;
  padding: 2.8rem 1.25rem 1.75rem;
  animation: fadeUp .5s ease both;
}
.wi {
  width: 58px;
  height: 58px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: .85rem;
  border: 1px solid var(--border);
  border-radius: 18px;
  background: linear-gradient(145deg, #ffffff, #edf2ff);
  box-shadow: 0 12px 30px rgba(49,87,213,0.10);
  font-size: 1.8rem;
}
.welcome h2 {
  font-family: var(--font-display) !important;
  font-size: 1.7rem !important;
  font-weight: 600 !important;
  color: var(--text-primary) !important;
  margin-bottom: .5rem;
  letter-spacing: -.01em;
}
.welcome p {
  color: var(--text-secondary) !important;
  font-size: .88rem !important;
  line-height: 1.6;
}

/* ════════════════════
   SUGGESTION BUTTONS
   ════════════════════ */
.sug-btn .stButton > button {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  color: var(--text-secondary) !important;
  border-radius: var(--radius-lg) !important;
  padding: .75rem 1.1rem !important;
  font-size: .8rem !important;
  text-align: left !important;
  transition: all .18s ease !important;
  line-height: 1.4 !important;
}
.sug-btn .stButton > button:hover {
  background: var(--accent-dim) !important;
  border-color: var(--accent) !important;
  color: var(--accent) !important;
  transform: translateY(-2px) !important;
  box-shadow: var(--shadow-sm) !important;
}

/* ════════════════════
   ROUTE BADGE / TIMESTAMP / SOURCE CHIPS
   ════════════════════ */
.route-badge {
  display: inline-block;
  background: var(--accent-dim);
  border: 1px solid var(--accent-glow);
  color: var(--accent) !important;
  font-family: var(--font-mono) !important;
  font-size: .65rem !important;
  font-weight: 600;
  padding: .12rem .55rem;
  border-radius: 20px;
  letter-spacing: .05em;
  text-transform: uppercase;
}
.ts-badge {
  display: inline-block;
  font-family: var(--font-mono) !important;
  font-size: .62rem !important;
  color: var(--text-muted) !important;
  padding: .1rem .45rem;
  border-radius: 6px;
  margin-left: .3rem;
  letter-spacing: .03em;
}
.src-row { display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .6rem; }
.src-chip {
  display: inline-flex; align-items: center; gap: .3rem;
  background: var(--bg-card);
  border: 1px solid var(--border);
  color: var(--text-secondary) !important;
  font-family: var(--font-mono) !important;
  font-size: .67rem !important;
  padding: .22rem .65rem;
  border-radius: 8px;
  transition: border-color .15s, color .15s, background .15s;
}
.src-chip:hover {
  border-color: var(--accent);
  color: var(--accent) !important;
  background: var(--accent-dim);
}
.src-chip b { color: var(--accent) !important; }

/* ════════════════════
   CONVERSATION GROUP LABELS
   ════════════════════ */
.conv-group-label {
  display: block;
  font-size: .62rem !important;
  font-weight: 600 !important;
  color: var(--text-muted) !important;
  text-transform: uppercase;
  letter-spacing: .1em;
  padding: .7rem .4rem .3rem;
  font-family: var(--font-sans) !important;
}

/* ════════════════════
   THINKING ANIMATION — signature element
   ════════════════════ */
.thinking-dots {
  display: flex; align-items: center; gap: .4rem;
  padding: .65rem 1rem;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-bubble);
  width: fit-content;
  box-shadow: var(--shadow-sm);
}
.dot {
  width: 6px; height: 6px;
  background: var(--text-muted);
  border-radius: 50%;
  animation: bounce 1.3s ease-in-out infinite;
}
.dot:nth-child(2) { animation-delay: .15s; background: var(--accent-light); }
.dot:nth-child(3) { animation-delay: .3s; background: var(--accent); }

/* ════════════════════
   CODE BLOCKS
   ════════════════════ */
code {
  background: #f0ece3 !important;
  color: var(--accent) !important;
  font-family: var(--font-mono) !important;
  border: 1px solid var(--border) !important;
  border-radius: 5px !important;
  padding: .12rem .38rem !important;
  font-size: .8rem !important;
}
pre {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-bright) !important;
  border-radius: var(--radius) !important;
  padding: 1rem 1.1rem !important;
  box-shadow: var(--shadow-sm) !important;
}
pre code { border: none !important; background: transparent !important; padding: 0 !important; }

/* ════════════════════
   SCROLLBAR
   ════════════════════ */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ════════════════════
   TYPOGRAPHY
   ════════════════════ */
p, li, small { color: var(--text-secondary) !important; }
label { color: var(--text-secondary) !important; font-weight: 500 !important; }
h1, h2, h3 { color: var(--text-primary) !important; font-family: var(--font-display) !important; letter-spacing: -.01em; }
strong, b { color: var(--text-primary) !important; font-weight: 600 !important; }
hr { border-color: var(--border) !important; margin: .5rem 0 !important; }
a { color: var(--accent) !important; text-decoration: none; }
a:hover { color: var(--accent-light) !important; }

/* ════════════════════
   ALERTS & NOTIFICATIONS
   ════════════════════ */
[data-testid="stAlert"] {
  background: var(--bg-card) !important;
  border-radius: var(--radius) !important;
  border: 1px solid var(--border) !important;
}

/* ════════════════════
   THUMB BUTTONS
   ════════════════════ */
.thumb .stButton > button {
  background: transparent !important;
  border: none !important;
  color: var(--text-muted) !important;
  font-size: 1rem !important;
  padding: .2rem .4rem !important;
  border-radius: 8px !important;
  min-height: auto !important;
  transition: all .15s !important;
}
.thumb .stButton > button:hover {
  background: var(--accent-dim) !important;
  color: var(--accent) !important;
  transform: scale(1.2) !important;
  box-shadow: none !important;
}

/* ════════════════════
   SPINNER & PROGRESS & METRICS
   ════════════════════ */
[data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }
[data-testid="stProgressBar"] > div {
  background: var(--accent) !important;
  border-radius: 4px;
}
[data-testid="stMetric"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  padding: .8rem 1rem !important;
}
[data-testid="stMetricValue"] { color: var(--text-primary) !important; font-family: var(--font-mono) !important; }
[data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size: .7rem !important; }

/* ════════════════════
   KEYFRAMES
   ════════════════════ */
@keyframes bounce {
  0%, 80%, 100% { transform: translateY(0) scale(.9); opacity: .5; }
  40%           { transform: translateY(-6px) scale(1.05); opacity: 1; }
}
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}

@media (max-width: 900px) {
  section[data-testid="stSidebar"] { min-width: 250px !important; max-width: 250px !important; }
  .block-container { padding-left: 1.25rem !important; padding-right: 1.25rem !important; }
  .wa-bubble { max-width: 88%; }
  .stats-row { gap: .35rem; }
  .stat-box { padding: .45rem .35rem; }
}

@media (max-width: 640px) {
  section[data-testid="stSidebar"] { min-width: 220px !important; max-width: 220px !important; }
  .block-container { max-width: 100% !important; padding-left: .75rem !important; padding-right: .75rem !important; }
  .topbar { padding-left: .25rem; }
  .topbar h1 { font-size: 1.05rem !important; }
  .wa-bubble { max-width: 92%; font-size: .86rem; }
  .welcome { padding-top: 2rem; }
  .welcome h2 { font-size: 1.35rem !important; }
  .stats-row { display: grid; grid-template-columns: repeat(2, 1fr); }
  div[data-testid="stBottomBlockContainer"] { padding-left: .25rem !important; padding-right: .25rem !important; }
}

</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  SESSION STATE INIT
# ══════════════════════════════════════════════
DEFAULTS = {
    "conv_id":       None,   # current conversation id
    "messages":      [],
    "pending_input": None,
    "model":         DEFAULT_MODEL,
    "source_filter": None,
    "last_pdf":      "",
    "regenerate":    False,
    "feedback":      {},     # msg_id -> "up"|"down"
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

db = load_db()

# Ensure we have a conversation loaded
if st.session_state["conv_id"] is None:
    convs = list_conversations()
    if convs:
        # Load most recent
        cdata = load_conversation(convs[0]["id"])
        if cdata:
            st.session_state["conv_id"]       = cdata["id"]
            st.session_state["messages"]      = cdata.get("messages", [])
            st.session_state["source_filter"] = cdata.get("source_filter")
    else:
        conv_id = new_conversation()
        st.session_state["conv_id"] = conv_id
        st.session_state["messages"] = []


def save_current():
    """Save current conversation to disk."""
    cid = st.session_state["conv_id"]
    if not cid:
        return
    existing = load_conversation(cid) or {}
    existing.update({
        "id":            cid,
        "messages":      st.session_state["messages"],
        "source_filter": st.session_state["source_filter"],
        "created":       existing.get("created", datetime.now().isoformat()),
        "title":         existing.get("title", "New Chat"),
    })
    # Auto-title from first user message
    first_user = next((m for m in st.session_state["messages"] if m.get("role") == "user"), None)
    if first_user and existing.get("title") == "New Chat":
        existing["title"] = auto_title(first_user["content"])
    save_conversation(cid, existing)


def switch_conversation(conv_id: str):
    """Load a different conversation."""
    save_current()
    cdata = load_conversation(conv_id)
    if cdata:
        st.session_state["conv_id"]       = conv_id
        st.session_state["messages"]      = cdata.get("messages", [])
        st.session_state["source_filter"] = cdata.get("source_filter")
        st.session_state["pending_input"] = None


# ══════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════
with st.sidebar:
    # Logo + model selector
    st.markdown("""
    <div style="padding:.35rem .15rem 1rem;display:flex;align-items:center;gap:.65rem">
      <span style="width:38px;height:38px;border-radius:11px;display:inline-flex;align-items:center;justify-content:center;background:#edf2ff;border:1px solid #dde5fb;font-size:1.15rem">🧠</span>
      <div>
        <div style="font-size:1rem;font-weight:700;color:var(--text-primary);font-family:var(--font-display);letter-spacing:-.01em">Second Brain</div>
        <div style="font-size:.58rem;color:var(--text-muted);letter-spacing:.09em;text-transform:uppercase;margin-top:.12rem;font-family:var(--font-mono)">Offline document assistant</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Model picker
    models = get_ollama_models()
    if st.session_state["model"] not in models:
        st.session_state["model"] = models[0]
    chosen_model = st.selectbox(
        "Model", models,
        index=models.index(st.session_state["model"]),
        label_visibility="collapsed",
    )
    st.session_state["model"] = chosen_model

    st.divider()

    # File filter
    st.markdown("**🔍 Search Scope**")
    all_srcs = get_all_sources(db)
    if all_srcs:
        opts = ["📁 All Files"] + all_srcs
        cur_sf = st.session_state.get("source_filter")
        idx = (all_srcs.index(cur_sf) + 1) if cur_sf in all_srcs else 0
        choice = st.selectbox("Filter", opts, index=idx, label_visibility="collapsed", key="sidebar_filter")
        st.session_state["source_filter"] = None if choice == "📁 All Files" else choice
    else:
        st.caption("No files uploaded yet")
    st.divider()

    # New Chat
    if st.button("＋  New Chat", use_container_width=True, type="primary"):
        save_current()
        conv_id = new_conversation()
        st.session_state["conv_id"]       = conv_id
        st.session_state["messages"]      = []
        st.session_state["pending_input"] = None
        st.session_state["source_filter"] = None
        st.rerun()
        

    st.markdown("<div style='height:.3rem'></div>", unsafe_allow_html=True)

    # Conversation History
    all_convs = list_conversations()
    current_id = st.session_state["conv_id"]

    if all_convs:
        groups = group_by_date(all_convs)
        for group_name, group_convs in groups.items():
            st.markdown(f'<span class="conv-group-label">{group_name}</span>', unsafe_allow_html=True)
            for c in group_convs:
                is_active = c["id"] == current_id
                label = ("● " if is_active else "") + c["title"]
                col_t, col_d = st.columns([5, 1])
                with col_t:
                    if st.button(
                        label,
                        key=f"conv_{c['id']}",
                        use_container_width=True,
                        help=f"{c['msg_count']} messages",
                        type="secondary" if not is_active else "primary",
                    ):
                        switch_conversation(c["id"])
                        st.rerun()
                with col_d:
                    if st.button("×", key=f"del_conv_{c['id']}", help="Delete"):
                        delete_conversation(c["id"])
                        if c["id"] == current_id:
                            remaining = [x for x in all_convs if x["id"] != c["id"]]
                            if remaining:
                                switch_conversation(remaining[0]["id"])
                            else:
                                new_id = new_conversation()
                                st.session_state["conv_id"] = new_id
                                st.session_state["messages"] = []
                        st.rerun()

    st.divider()

    # Knowledge Base (collapsible)
    with st.expander("📁 Knowledge Base", expanded=False):
        uploaded = st.file_uploader("Add PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded:
            upload_sig = (uploaded.name, uploaded.size)
            if st.session_state.get("last_uploaded_sig") != upload_sig:
                tmp = Path("./knowledge_base"); tmp.mkdir(exist_ok=True)
                sp  = tmp / uploaded.name
                sp.write_bytes(uploaded.read())
                st.session_state["last_pdf"] = str(sp)
                with st.spinner("Indexing…"):
                    res = ingest_pdf(str(sp), db)
                st.session_state["last_uploaded_sig"] = upload_sig
                if res["status"] == "ok":
                    st.success(f"✅ {res['source']}\n{res['text']} chunks · {res['tables']} tables")
                elif res["status"] == "exists":
                    st.info(f"Already stored: **{res['source']}**")
                else:
                    st.error("Could not extract content.")

        sources_list = get_all_sources(db)
        for src in sources_list:
            s = get_source_stats(db, src)
            c1, c2, c3 = st.columns([3, 1, 1])
            with c1:
                is_active = st.session_state.get("source_filter") == src
                cls = "src-active" if is_active else ""
                if st.button(f"{'📌' if is_active else '📄'} {src}", key=f"src_{src}",
                             help="Click to filter by this file", use_container_width=True):
                    st.session_state["source_filter"] = src if not is_active else None
                    st.rerun()
            with c2:
                st.markdown(
                    f"<span style='color:var(--text-muted);font-size:.63rem'>{s['text']}c {s['tables']}t</span>",
                    unsafe_allow_html=True
                )
            with c3:
                if st.button("🗑", key=f"delsrc_{src}"):
                    if delete_source(db, src):
                        st.rerun()


# ══════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════
sources = get_all_sources(db)
current_title = "New Chat"
if st.session_state["conv_id"]:
    cdata = load_conversation(st.session_state["conv_id"])
    if cdata:
        current_title = cdata.get("title", "New Chat")

# ── Top bar ──────────────────────────────────
col_tb, col_actions = st.columns([3, 1])
with col_tb:
    st.markdown(f"""
    <div class="topbar">
      <div class="topbar-left">
        <div>
          <h1>{html.escape(current_title)}</h1>
          <div class="conv-title-bar"><span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:#14b8a6;margin-right:.35rem"></span>Ollama · {html.escape(st.session_state['model'])}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

with col_actions:
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    msgs_for_export = st.session_state["messages"]
    if msgs_for_export:
        export_md = export_chat_md(msgs_for_export, current_title)
        st.download_button(
            "⬇ Export",
            data=export_md,
            file_name=f"{current_title[:30]}.md",
            mime="text/markdown",
            use_container_width=True,
        )

# ── Stats ────────────────────────────────────
if sources:
    total_chunks = sum(get_source_stats(db, s)["total"] for s in sources)
    total_tables = sum(get_source_stats(db, s)["tables"] for s in sources)
    st.markdown(f"""
    <div class="stats-row">
      <div class="stat-box"><div class="stat-num">{len(sources)}</div><div class="stat-lbl">Files</div></div>
      <div class="stat-box"><div class="stat-num">{total_chunks}</div><div class="stat-lbl">Chunks</div></div>
      <div class="stat-box"><div class="stat-num">{total_tables}</div><div class="stat-lbl">Tables</div></div>
      <div class="stat-box"><div class="stat-num">{len([m for m in st.session_state['messages'] if m.get('role')=='user'])}</div><div class="stat-lbl">Turns</div></div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  KEY DESIGN: Capture input FIRST
# ─────────────────────────────────────────────
user_input = st.chat_input(
    placeholder="Ask anything… or type @filename to search a specific file",
)

model = st.session_state["model"]

# Handle regenerate flag
if st.session_state.get("regenerate"):
    st.session_state["regenerate"] = False
    msgs = st.session_state["messages"]
    # Remove last assistant message
    if msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    # Re-set pending to last user message
    last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
    if last_user:
        st.session_state["pending_input"] = last_user["content"]

# Push new user input to state immediately (before rendering)
if user_input and user_input.strip():
    q = user_input.strip()
    # Handle @mention → set source_filter automatically
    clean_q, mentioned_src = parse_at_mention(q, sources)
    if mentioned_src:
        st.session_state["source_filter"] = mentioned_src
        q = clean_q

    ts = datetime.now().strftime("%H:%M")
    st.session_state["messages"].append({
        "role":      "user",
        "content":   q,
        "timestamp": ts,
    })
    st.session_state["pending_input"] = q


# ─────────────────────────────────────────────
#  RENDER CONVERSATION
# ─────────────────────────────────────────────
messages  = st.session_state["messages"]
pending   = st.session_state.get("pending_input")
feedback  = st.session_state.get("feedback", {})

if not messages:
    st.markdown('<div class="chat-area">', unsafe_allow_html=True)
    # Welcome / empty state
    if not sources:
        st.markdown("""
        <div class="welcome">
          <div class="wi">🧠</div>
          <h2>Build your knowledge base</h2>
          <p>Upload a PDF from <b>Knowledge Base</b>, then ask questions across all your documents.</p>
          <div style="margin:1.25rem auto 0;max-width:420px;border:1px dashed var(--border-bright);border-radius:14px;padding:.8rem 1rem;color:var(--text-muted);font-size:.78rem">
            100% local · Powered by Ollama
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="welcome">
          <div class="wi">✦</div>
          <h2>What would you like to explore?</h2>
          <p>Ask a question, summarize a topic, or compare details across your documents.</p>
        </div>""", unsafe_allow_html=True)
        sug = [
            ("📝","Summarize the document"),
            ("📊","Show all data from tables"),
            ("🔍","What are the main points?"),
            ("💡","What are the key findings?"),
            ("📈","Find important trends"),
            ("🗂","List files and topics"),
        ]
        cols = st.columns(3)
        for i, (icon, text) in enumerate(sug):
            with cols[i % 3]:
                st.markdown('<div class="sug-btn">', unsafe_allow_html=True)
                if st.button(f"{icon} {text}", key=f"sug_{i}", use_container_width=True):
                    ts = datetime.now().strftime("%H:%M")
                    st.session_state["messages"].append({"role":"user","content":text,"timestamp":ts})
                    st.session_state["pending_input"] = text
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown('<div class="chat-area">', unsafe_allow_html=True)
    # Determine which messages to render from history vs. fresh
    if pending and messages and messages[-1].get("role") == "user" and messages[-1].get("content") == pending:
        history_slice = messages[:-1]
    else:
        history_slice = messages
        pending = None

    # Render historical messages
    for i, msg in enumerate(history_slice):
        role    = msg.get("role", "user")
        content = msg.get("content", "")
        label   = msg.get("label", "")
        srcs    = msg.get("sources", [])
        ts      = msg.get("timestamp", "")
        msg_id  = f"msg_{i}"

        if role == "user":
            st.markdown(f"""<div class="wa-row wa-right">
  <div class="wa-bubble wa-user">
    <div class="wa-text">{html.escape(content)}</div>
    <div class="wa-meta">{html.escape(ts)}</div>
  </div>
</div>""", unsafe_allow_html=True)
        else:
            src_chips = ""
            if srcs:
                seen = set()
                chips = ""
                for d in srcs:
                    s = d.get("source","?") if isinstance(d,dict) else d.metadata.get("source","?")
                    p = d.get("page","?") if isinstance(d,dict) else d.metadata.get("page","?")
                    k = (s, p)
                    if k not in seen:
                        seen.add(k)
                        pg = int(p)+1 if isinstance(p,(int,float)) else p
                        chips += f'<span class="src-chip">📄 {html.escape(str(s))} p.{html.escape(str(pg))}</span>'
                if chips:
                    src_chips = f'<div class="wa-src">{chips}</div>'
            st.markdown(f"""<div class="wa-row wa-left">
  <div class="wa-bubble wa-ai">
    <div class="wa-label">{html.escape(label)}</div>
    <div class="wa-text">{format_message_html(content)}</div>
    {src_chips}
    <div class="wa-meta">{html.escape(ts)}</div>
  </div>
</div>""", unsafe_allow_html=True)

            # Action buttons (feedback + regenerate) on the latest assistant message
            if not pending and i == len(history_slice) - 1:
                cur_fb = feedback.get(msg_id)
                a1, a2, a3, _ = st.columns([1, 1, 2, 10])
                with a1:
                    st.markdown('<div class="thumb">', unsafe_allow_html=True)
                    if st.button("👍" if cur_fb != "up" else "👍✓", key=f"up_{msg_id}", help="Helpful"):
                        st.session_state["feedback"][msg_id] = "up"
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
                with a2:
                    st.markdown('<div class="thumb">', unsafe_allow_html=True)
                    if st.button("👎" if cur_fb != "down" else "👎✓", key=f"down_{msg_id}", help="Not helpful"):
                        st.session_state["feedback"][msg_id] = "down"
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
                with a3:
                    st.markdown('<div class="thumb">', unsafe_allow_html=True)
                    if st.button("🔄 Regenerate", key=f"regen_{msg_id}", help="Regenerate response"):
                        st.session_state["regenerate"] = True
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

    # ── PENDING: Render user bubble + stream AI response NOW ──
    if pending:
        st.session_state["pending_input"] = None  # clear

        # 1) User bubble
        ts_now = datetime.now().strftime("%H:%M")
        st.markdown(f"""<div class="wa-row wa-right">
  <div class="wa-bubble wa-user">
    <div class="wa-text">{html.escape(pending)}</div>
    <div class="wa-meta">{ts_now}</div>
  </div>
</div>""", unsafe_allow_html=True)

        # 2) Build history
        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in messages[:-1]
            if m.get("role") in ("user", "assistant")
        ]

        sel = st.session_state.get("source_filter")

        # 3) Show loading indicator while routing
        resp_ph = st.empty()
        resp_ph.markdown("""<div class="wa-row wa-left">
  <div class="wa-bubble wa-ai" style="text-align:center;padding:1.2rem">
    <div class="thinking-dots">
      <div class="dot"></div>
      <div class="dot"></div>
      <div class="dot"></div>
    </div>
    <div style="font-size:.7rem;color:var(--text-muted);margin-top:.5rem">Analyzing your documents...</div>
  </div>
</div>""", unsafe_allow_html=True)

        route = route_question(pending, sel, db, history_for_llm, model)

        label        = route["label"]
        sources_used = route.get("sources", [])
        sources_meta = [
            d.metadata if hasattr(d, "metadata") else d
            for d in sources_used
        ]

        # 4) Stream or direct, wrapped in bubble HTML
        def make_bubble_html(content: str, label: str, sources_meta: list) -> str:
            seen, chips = set(), ""
            for d in sources_meta:
                s = d.get("source","?") if isinstance(d,dict) else d.metadata.get("source","?")
                p = d.get("page","?") if isinstance(d,dict) else d.metadata.get("page","?")
                k = (s, p)
                if k not in seen:
                    seen.add(k)
                    pg = int(p)+1 if isinstance(p,(int,float)) else p
                    chips += f'<span class="src-chip">📄 {html.escape(str(s))} p.{html.escape(str(pg))}</span>'
            src_html = f'<div class="wa-src">{chips}</div>' if chips else ""
            ts = datetime.now().strftime("%H:%M")
            safe = format_message_html(content)
            return f"""<div class="wa-row wa-left">
  <div class="wa-bubble wa-ai">
    <div class="wa-label">{html.escape(label)}</div>
    <div class="wa-text">{safe}</div>
    {src_html}
    <div class="wa-meta">{html.escape(ts)}</div>
  </div>
</div>"""

        if route["mode"] == "direct":
            answer = route["answer"]
            resp_ph.markdown(make_bubble_html(answer, label, sources_meta), unsafe_allow_html=True)
        else:
            answer = ""
            for token in stream_ollama(route["system"], history_for_llm, route["user_msg"], model,
                                       route.get("num_predict", 1024)):
                answer += token
                resp_ph.markdown(make_bubble_html(answer + "▌", label, sources_meta), unsafe_allow_html=True)
            resp_ph.markdown(make_bubble_html(answer, label, sources_meta), unsafe_allow_html=True)

        # 5) Persist
        st.session_state["messages"].append({
            "role":      "assistant",
            "content":   answer,
            "label":     label,
            "sources":   sources_meta,
            "timestamp": datetime.now().strftime("%H:%M"),
        })
        save_current()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

if not sources:
    st.info("⬅️ Open **Knowledge Base** in the sidebar and upload a PDF to start chatting.")