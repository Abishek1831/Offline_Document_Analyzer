"""
SecondBrain Workspace — Obsidian Neural Edition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A completely redesigned offline AI document intelligence workspace
powered by Ollama, ChromaDB, and Sentence Transformers.

Views:
  • Chat      — Structured AI answer cards, streaming, @filename mentions,
                response style control, feedback, regenerate, Markdown/JSON export
  • Documents — Multi-file drag & drop uploader (PDF, TXT, DOCX, CSV, XLSX),
                document cards with quick actions, and chunk/table inspector
  • Analytics — Workspace metrics, chunk distribution charts, Ollama health
                monitor, and bulk conversation export
"""
from __future__ import annotations

import html
import io
import json
import re
import uuid
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pdfplumber
import requests
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

warnings.filterwarnings("ignore")

# Optional multi-format parsers (all listed in requirements.txt)
try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    from openpyxl import load_workbook
except ImportError:
    load_workbook = None

# ── Configuration ─────────────────────────────────────────────────────────────
CHROMA_DIR = "./second_brain_db"
KB_DIR = Path("./knowledge_base")
KB_DIR.mkdir(exist_ok=True)
CONVERSATIONS_DIR = Path("./conversations")
CONVERSATIONS_DIR.mkdir(exist_ok=True)

DEFAULT_MODEL = "gemma3:1b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_BASE = "http://localhost:11434"
OLLAMA_GEN = f"{OLLAMA_BASE}/api/generate"
OLLAMA_CHAT = f"{OLLAMA_BASE}/api/chat"
OLLAMA_TAGS = f"{OLLAMA_BASE}/api/tags"
K_CHUNKS = 6
SUPPORTED_TYPES = ["pdf", "txt", "docx", "csv", "xlsx"]

STYLE_PRESETS = {
    "Precise": {"temperature": 0.2, "top_p": 0.7, "top_k": 15},
    "Balanced": {"temperature": 0.5, "top_p": 0.85, "top_k": 25},
    "Creative": {"temperature": 0.85, "top_p": 0.95, "top_k": 40},
}


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERSATION PERSISTENCE
# ══════════════════════════════════════════════════════════════════════════════
def list_conversations(search_query: str = "") -> list[dict]:
    convs = []
    q = search_query.strip().lower()
    for f in sorted(
        CONVERSATIONS_DIR.glob("*.json"),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    ):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            title = data.get("title", "New Chat")
            if q and q not in title.lower():
                # Also search message content
                msg_match = any(
                    q in str(m.get("content", "")).lower()
                    for m in data.get("messages", [])
                )
                if not msg_match:
                    continue
            convs.append({
                "id": f.stem,
                "title": title,
                "created": data.get("created", ""),
                "pinned": bool(data.get("pinned", False)),
                "msg_count": len([m for m in data.get("messages", []) if m.get("role") == "user"]),
            })
        except Exception:
            continue
    # Pinned conversations float to the top
    convs.sort(key=lambda c: not c["pinned"])
    return convs


def load_conversation(conv_id: str) -> dict | None:
    f = CONVERSATIONS_DIR / f"{conv_id}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except Exception:
        return None


def save_conversation(conv_id: str, data: dict) -> None:
    f = CONVERSATIONS_DIR / f"{conv_id}.json"
    f.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def delete_conversation(conv_id: str) -> None:
    f = CONVERSATIONS_DIR / f"{conv_id}.json"
    if f.exists():
        f.unlink()


def new_conversation(source_filter: str | None = None) -> str:
    conv_id = str(uuid.uuid4())[:8]
    save_conversation(conv_id, {
        "id": conv_id,
        "title": "New Chat",
        "created": datetime.now().isoformat(),
        "pinned": False,
        "messages": [],
        "source_filter": source_filter,
    })
    return conv_id


def auto_title(text: str) -> str:
    words = text.strip().split()[:7]
    title = " ".join(words)
    return (title[:44] + "…") if len(title) > 44 else title


def group_conversations(convs: list[dict]) -> dict[str, list[dict]]:
    today = datetime.now().date()
    yest = today - timedelta(days=1)
    week = today - timedelta(days=7)
    groups: dict[str, list[dict]] = {
        "Pinned": [],
        "Today": [],
        "Yesterday": [],
        "Last 7 Days": [],
        "Older": [],
    }
    for c in convs:
        if c.get("pinned"):
            groups["Pinned"].append(c)
            continue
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


# ══════════════════════════════════════════════════════════════════════════════
#  OLLAMA CLIENT
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=20)
def check_ollama() -> tuple[bool, list[str]]:
    try:
        r = requests.get(OLLAMA_TAGS, timeout=3)
        if r.ok:
            models = [m["name"] for m in r.json().get("models", [])]
            return True, models if models else [DEFAULT_MODEL]
    except Exception:
        pass
    return False, [DEFAULT_MODEL]


def ask_ollama(prompt: str, model: str, style: str = "Balanced") -> str:
    opts = STYLE_PRESETS.get(style, STYLE_PRESETS["Balanced"])
    collected: list[str] = []
    try:
        with requests.post(
            OLLAMA_GEN,
            json={
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    **opts,
                    "num_ctx": 4096,
                    "num_predict": 1024,
                    "num_thread": 4,
                    "repeat_penalty": 1.1,
                },
            },
            stream=True,
            timeout=120,
        ) as resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    tok = chunk.get("response", "")
                    if tok:
                        collected.append(tok)
                    if chunk.get("done"):
                        break
                except json.JSONDecodeError:
                    continue
        return "".join(collected).strip() or "⚠️ Empty response from model."
    except requests.exceptions.ConnectionError:
        return "❌ Ollama is offline. Start it in your terminal with `ollama serve`."
    except Exception as e:
        return f"❌ Error: {e}"


def stream_ollama(
    system: str,
    history: list[dict],
    user_msg: str,
    model: str,
    num_predict: int = 1024,
    style: str = "Balanced",
):
    opts = STYLE_PRESETS.get(style, STYLE_PRESETS["Balanced"])
    msgs = [{"role": h["role"], "content": h["content"]} for h in history[-6:]]
    full_prompt = f"{system}\n\n{user_msg}" if system else user_msg
    msgs.append({"role": "user", "content": full_prompt})
    try:
        with requests.post(
            OLLAMA_CHAT,
            json={
                "model": model,
                "messages": msgs,
                "stream": True,
                "options": {
                    **opts,
                    "num_ctx": 4096,
                    "num_predict": num_predict,
                    "num_thread": 4,
                    "repeat_penalty": 1.1,
                },
            },
            stream=True,
            timeout=120,
        ) as resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    tok = chunk.get("message", {}).get("content", "")
                    if tok:
                        yield tok
                    if chunk.get("done"):
                        break
                except json.JSONDecodeError:
                    continue
    except requests.exceptions.ConnectionError:
        yield "❌ Ollama is offline. Start it in your terminal with `ollama serve`."
    except Exception as e:
        yield f"❌ Error: {e}"


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-FORMAT DOCUMENT INGESTION
# ══════════════════════════════════════════════════════════════════════════════
def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=90,
        separators=["\n\n", "\n", ". ", " "],
    )


def extract_documents(file_path: str, source: str) -> tuple[list[Document], list[Document]]:
    """Extract (text_docs, table_docs) from PDF, TXT, DOCX, CSV, or XLSX."""
    ext = Path(file_path).suffix.lower()
    text_docs: list[Document] = []
    table_docs: list[Document] = []
    splitter = _splitter()

    if ext == ".pdf":
        with pdfplumber.open(file_path) as pdf:
            for pg, page in enumerate(pdf.pages):
                txt = (page.extract_text() or "").replace("\x00", "").strip()
                if txt:
                    text_docs.append(Document(
                        page_content=txt,
                        metadata={"source": source, "page": pg, "doc_type": "text", "ext": "PDF"},
                    ))
                for table in (page.extract_tables() or []):
                    if not table or len(table) < 2:
                        continue
                    try:
                        header = [str(h or f"col{i}").strip() for i, h in enumerate(table[0])]
                        rows = [[str(c or "").strip() for c in row] for row in table[1:]]
                        df = pd.DataFrame(rows, columns=header)
                        df.dropna(how="all", inplace=True)
                        csv = df.to_csv(index=False)
                    except Exception:
                        csv = "\n".join(",".join(str(c) for c in r) for r in table)
                    table_docs.append(Document(
                        page_content=csv,
                        metadata={"source": source, "page": pg, "doc_type": "table", "ext": "PDF"},
                    ))
        if text_docs:
            text_docs = splitter.split_documents(text_docs)
            for c in text_docs:
                c.metadata.update({"source": source, "doc_type": "text", "ext": "PDF"})

    elif ext == ".txt":
        raw = ""
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                raw = Path(file_path).read_text(encoding=enc, errors="ignore").strip()
                break
            except Exception:
                continue
        if raw:
            base = [Document(page_content=raw, metadata={"source": source, "page": 0, "doc_type": "text", "ext": "TXT"})]
            text_docs = splitter.split_documents(base)
            for c in text_docs:
                c.metadata.update({"source": source, "doc_type": "text", "ext": "TXT"})

    elif ext == ".docx" and DocxDocument is not None:
        doc = DocxDocument(file_path)
        paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if paras:
            joined = "\n\n".join(paras)
            base = [Document(page_content=joined, metadata={"source": source, "page": 0, "doc_type": "text", "ext": "DOCX"})]
            text_docs = splitter.split_documents(base)
            for c in text_docs:
                c.metadata.update({"source": source, "doc_type": "text", "ext": "DOCX"})
        for idx, tbl in enumerate(doc.tables):
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            if len(rows) >= 2:
                try:
                    df = pd.DataFrame(rows[1:], columns=rows[0])
                    csv = df.to_csv(index=False)
                except Exception:
                    csv = "\n".join(",".join(r) for r in rows)
                table_docs.append(Document(
                    page_content=csv,
                    metadata={"source": source, "page": idx, "doc_type": "table", "ext": "DOCX"},
                ))

    elif ext == ".csv":
        df = pd.read_csv(file_path)
        csv = df.to_csv(index=False)
        table_docs.append(Document(
            page_content=csv,
            metadata={"source": source, "page": 0, "doc_type": "table", "ext": "CSV"},
        ))
        summary = f"CSV file {source} with {len(df)} rows and columns: {', '.join(map(str, df.columns))}."
        text_docs.append(Document(
            page_content=summary + "\n\n" + csv[:1500],
            metadata={"source": source, "page": 0, "doc_type": "text", "ext": "CSV"},
        ))

    elif ext == ".xlsx" and load_workbook is not None:
        wb = load_workbook(file_path, data_only=True)
        for s_idx, ws in enumerate(wb.worksheets):
            rows = [
                ["" if v is None else str(v) for v in row]
                for row in ws.iter_rows(values_only=True)
                if any(v is not None and str(v).strip() for v in row)
            ]
            if len(rows) >= 2:
                try:
                    df = pd.DataFrame(rows[1:], columns=rows[0])
                    csv = df.to_csv(index=False)
                except Exception:
                    csv = "\n".join(",".join(r) for r in rows)
                table_docs.append(Document(
                    page_content=csv,
                    metadata={"source": source, "page": s_idx, "doc_type": "table", "ext": "XLSX"},
                ))
                text_docs.append(Document(
                    page_content=f"Sheet {ws.title}:\n" + csv[:1500],
                    metadata={"source": source, "page": s_idx, "doc_type": "text", "ext": "XLSX"},
                ))

    return text_docs, table_docs


def get_full_text(file_path: str) -> str:
    p = Path(file_path)
    ext = p.suffix.lower()
    try:
        if ext == ".pdf":
            with pdfplumber.open(file_path) as pdf:
                return "\n".join(pg.extract_text() or "" for pg in pdf.pages).replace("\x00", "").strip()
        if ext == ".txt":
            return p.read_text(encoding="utf-8", errors="ignore").strip()
        if ext == ".docx" and DocxDocument is not None:
            doc = DocxDocument(file_path)
            return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
        if ext == ".csv":
            return pd.read_csv(file_path).to_string(index=False)
        if ext == ".xlsx" and load_workbook is not None:
            wb = load_workbook(file_path, data_only=True)
            lines = []
            for ws in wb.worksheets:
                lines.append(f"=== Sheet: {ws.title} ===")
                for row in ws.iter_rows(values_only=True):
                    vals = ["" if v is None else str(v) for v in row]
                    if any(v.strip() for v in vals):
                        lines.append(" | ".join(vals))
            return "\n".join(lines)
    except Exception:
        pass
    return ""


# ══════════════════════════════════════════════════════════════════════════════
#  VECTOR STORE (ChromaDB)
# ══════════════════════════════════════════════════════════════════════════════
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


def get_all_sources(db) -> list[str]:
    try:
        r = db.get(include=["metadatas"])
        return sorted({m["source"] for m in (r.get("metadatas") or []) if m and m.get("source")})
    except Exception:
        return []


def get_source_stats(db, source: str) -> dict:
    try:
        r = db.get(where={"source": {"$eq": source}}, include=["metadatas"])
        metas = r.get("metadatas") or []
        ext = Path(source).suffix.lstrip(".").upper() or "DOC"
        return {
            "text": sum(1 for m in metas if m.get("doc_type") == "text"),
            "tables": sum(1 for m in metas if m.get("doc_type") == "table"),
            "total": len(metas),
            "ext": ext,
        }
    except Exception:
        return {"text": 0, "tables": 0, "total": 0, "ext": "DOC"}


def ingest_file(file_path: str, db) -> dict:
    source = Path(file_path).name
    if source in get_all_sources(db):
        return {"status": "exists", "source": source, **get_source_stats(db, source)}
    try:
        t_docs, tb_docs = extract_documents(file_path, source)
    except Exception as e:
        return {"status": "error", "source": source, "error": str(e), "text": 0, "tables": 0, "total": 0}
    all_docs = t_docs + tb_docs
    if not all_docs:
        return {"status": "empty", "source": source, "text": 0, "tables": 0, "total": 0}
    db.add_documents(all_docs)
    return {
        "status": "ok",
        "source": source,
        "text": len(t_docs),
        "tables": len(tb_docs),
        "total": len(all_docs),
    }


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


def get_source_preview(db, source: str) -> list[dict]:
    try:
        r = db.get(where={"source": {"$eq": source}}, include=["documents", "metadatas"])
        items = []
        for doc_txt, meta in zip(r.get("documents") or [], r.get("metadatas") or []):
            items.append({
                "type": meta.get("doc_type", "text"),
                "page": int(meta.get("page", 0)) + 1,
                "content": doc_txt,
            })
        items.sort(key=lambda x: (x["type"] != "text", x["page"]))
        return items
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════════════
#  RETRIEVAL & QUERY ROUTING
# ══════════════════════════════════════════════════════════════════════════════
def retrieve_chunks(question: str, source_filter: str | None, db) -> list[Document]:
    try:
        sk: dict = {"k": K_CHUNKS}
        if source_filter:
            sk["filter"] = {"source": {"$eq": source_filter}}
        return db.as_retriever(
            search_type="mmr",
            search_kwargs={**sk, "fetch_k": K_CHUNKS * 3, "lambda_mult": 0.7},
        ).invoke(question)
    except Exception:
        return []


def parse_at_mention(question: str, sources: list[str]) -> tuple[str, str | None]:
    match = re.search(r"@(\S+)", question)
    if match:
        mention = match.group(1).lower()
        for src in sources:
            if mention in src.lower():
                clean_q = question.replace(match.group(0), "").strip()
                return clean_q or question, src
    return question, None


def _resolve_target_path(source_filter: str | None, db) -> str:
    srcs = get_all_sources(db)
    target = source_filter or st.session_state.get("last_doc", "")
    if target and Path(target).exists():
        return target
    if target and (KB_DIR / target).exists():
        return str(KB_DIR / target)
    if srcs and (KB_DIR / srcs[0]).exists():
        return str(KB_DIR / srcs[0])
    return ""


def route_question(question: str, source_filter: str | None, db, model: str, style: str) -> dict:
    q_low = question.lower().strip()

    # 1. Summary
    if any(w in q_low for w in ["summarize", "summary", "overview", "what is this", "about this", "main topic", "tell me about"]):
        doc_path = _resolve_target_path(source_filter, db)
        if doc_path:
            text = get_full_text(doc_path)[:6500]
            prompt = (
                "Provide a well-structured summary with key takeaways, bullet points, "
                f"and important facts from this document.\n\nDocument ({Path(doc_path).name}):\n{text}\n\nSummary:"
            )
            return {
                "mode": "direct",
                "label": "Summary",
                "badge_class": "badge-summary",
                "answer": ask_ollama(prompt, model, style),
                "sources": [{"source": Path(doc_path).name, "page": 0}],
            }

    # 2. Full Content
    if any(w in q_low for w in ["full content", "full pdf", "entire document", "whole document", "full text", "complete document", "show everything"]):
        doc_path = _resolve_target_path(source_filter, db)
        if doc_path:
            text = get_full_text(doc_path)
            return {
                "mode": "stream",
                "label": "Full Content",
                "badge_class": "badge-full",
                "system": f"Present the following document content cleanly organized by section/page without omitting key details.\n\nDocument:\n{text[:6500]}",
                "user_msg": "Present the full document content clearly.",
                "num_predict": 2048,
                "sources": [{"source": Path(doc_path).name, "page": 0}],
            }

    # 3. Table / Numerical Analysis
    num_kws = ["above", "below", "more than", "less than", "greater", "fewer", "at least", "at most", "over", "under", "scored", "marks", "grade", "rank", "highest", "lowest", "top", "bottom", "count", "average", "total", "pass", "fail", "table", "row", "column"]
    if any(w in q_low for w in num_kws) or re.search(r"\b\d+\b", question):
        try:
            where = (
                {"$and": [{"source": {"$eq": source_filter}}, {"doc_type": {"$eq": "table"}}]}
                if source_filter
                else {"doc_type": {"$eq": "table"}}
            )
            r = db.get(where=where, include=["documents", "metadatas"])
            tdocs = [Document(page_content=d, metadata=m) for d, m in zip(r.get("documents", []), r.get("metadatas", []))]
        except Exception:
            tdocs = []
        if tdocs:
            table_lines: list[str] = []
            used_tdocs: list[Document] = []
            total_len = 0
            for d in tdocs[:5]:
                block_lines = []
                try:
                    df = pd.read_csv(io.StringIO(d.page_content))
                    src = d.metadata.get("source", "?")
                    pg = int(d.metadata.get("page", 0)) + 1
                    block_lines.append(f"[{src} p.{pg}]")
                    for _, row in df.iterrows():
                        block_lines.append(" | ".join(f"{col}: {row[col]}" for col in df.columns))
                except Exception:
                    block_lines.append(d.page_content[:2000])
                block = "\n".join(block_lines)
                if total_len + len(block) > 6000 and used_tdocs:
                    break
                table_lines.append(block)
                used_tdocs.append(d)
                total_len += len(block)
            csv_ctx = "\n\n".join(table_lines)
            return {
                "mode": "stream",
                "label": "Table Analysis",
                "badge_class": "badge-table",
                "system": (
                    "You are a precise data analyst. Analyze the structured table data below to answer the user's question accurately. "
                    "Use clean formatting or bullet points.\n\nTable data:\n" + csv_ctx
                ),
                "user_msg": question,
                "sources": used_tdocs[:3],
            }

    # 4. RAG Search
    chunks = retrieve_chunks(question, source_filter, db)
    if not chunks:
        return {
            "mode": "stream",
            "label": "General Chat",
            "badge_class": "badge-chat",
            "system": "You are SecondBrain, a sharp, helpful offline AI assistant. Give clear, concise, well-formatted answers.",
            "user_msg": question,
            "sources": [],
        }

    context = "\n---\n".join(
        f"[{d.metadata.get('source', '')} p.{int(d.metadata.get('page', 0)) + 1}]\n{d.page_content[:650]}"
        for d in chunks[:4]
    )
    return {
        "mode": "stream",
        "label": "RAG Answer",
        "badge_class": "badge-rag",
        "system": (
            "You are SecondBrain, a sharp offline document intelligence assistant. "
            "Use the retrieved excerpts below to ground your answer clearly with bullet points or bold key terms.\n\n"
            f"Context:\n{context}"
        ),
        "user_msg": question,
        "sources": chunks[:4],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  SAFE MARKDOWN & EXPORT HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def format_message_html(text: str) -> str:
    safe = html.escape(text)
    code_blocks: list[str] = []

    def _stash(m):
        idx = len(code_blocks)
        code_blocks.append(f"<pre><code>{m.group(2)}</code></pre>")
        return f"\x00CB{idx}\x00"

    safe = re.sub(r"```([a-zA-Z0-9_+-]*)\n?(.*?)```", _stash, safe, flags=re.DOTALL)
    safe = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", safe)
    safe = re.sub(r"\*\*([^\*\n]+)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"(?<!\*)\*([^\*\n]+)\*(?!\*)", r"<em>\1</em>", safe)
    for idx, block in enumerate(code_blocks):
        safe = safe.replace(f"\x00CB{idx}\x00", block)
    return safe


def render_source_chips(srcs: list) -> str:
    if not srcs:
        return ""
    seen = set()
    chips = []
    for d in srcs:
        s = d.get("source", "?") if isinstance(d, dict) else d.metadata.get("source", "?")
        p = d.get("page", 0) if isinstance(d, dict) else d.metadata.get("page", 0)
        key = (s, p)
        if key in seen:
            continue
        seen.add(key)
        pg = int(p) + 1 if isinstance(p, (int, float)) else p
        chips.append(f'<span class="sb-cite">📄 {html.escape(str(s))} · p.{html.escape(str(pg))}</span>')
    return f'<div class="sb-cites">{"".join(chips)}</div>' if chips else ""


def export_chat_md(messages: list[dict], title: str) -> str:
    lines = [f"# {title}\n", f"*Exported from SecondBrain · {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n\n---\n"]
    for m in messages:
        who = "**You**" if m["role"] == "user" else "**SecondBrain**"
        lbl = f" `{m['label']}`" if m.get("label") else ""
        ts = f" · {m['timestamp']}" if m.get("timestamp") else ""
        lines.append(f"\n{who}{lbl}{ts}\n\n{m['content']}\n")
    return "\n".join(lines)


def export_all_conversations_json() -> str:
    payload = []
    for f in sorted(CONVERSATIONS_DIR.glob("*.json")):
        try:
            payload.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return json.dumps(payload, indent=2, default=str)


def make_assistant_card_html(
    content: str,
    label: str,
    badge_class: str,
    sources_meta: list,
    ts: str,
    model_name: str,
) -> str:
    cites = render_source_chips(sources_meta)
    return f"""
    <div class="sb-answer-card">
      <div class="sb-card-head">
        <div class="sb-card-head-left">
          <span class="sb-ai-dot">✦</span>
          <span class="sb-ai-name">SecondBrain</span>
          <span class="sb-badge {html.escape(badge_class)}">{html.escape(label)}</span>
        </div>
        <div class="sb-card-head-right">{html.escape(model_name)} · {html.escape(ts)}</div>
      </div>
      <div class="sb-card-body">{format_message_html(content)}</div>
      {cites}
    </div>
    """


def badge_class_for_label(label: str) -> str:
    low = (label or "").lower()
    if "summary" in low:
        return "badge-summary"
    if "table" in low:
        return "badge-table"
    if "full" in low:
        return "badge-full"
    if "rag" in low:
        return "badge-rag"
    return "badge-chat"


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & OBSIDIAN NEURAL DESIGN SYSTEM
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="SecondBrain — Offline AI Workspace",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg:           #0B0D12;
  --bg-sidebar:   #0F1218;
  --surface:      #141821;
  --surface-2:    #1A202C;
  --surface-3:    #202736;
  --border:       #1F2633;
  --border-hi:    #2E384D;
  --text:         #F1F5F9;
  --text-dim:     #94A3B8;
  --text-muted:   #64748B;
  --cyan:         #22D3EE;
  --cyan-soft:    rgba(34, 211, 238, 0.12);
  --indigo:       #6366F1;
  --indigo-soft:  rgba(99, 102, 241, 0.14);
  --emerald:      #10B981;
  --emerald-soft: rgba(16, 185, 129, 0.14);
  --amber:        #F59E0B;
  --amber-soft:   rgba(245, 158, 11, 0.14);
  --rose:         #F43F5E;
  --rose-soft:    rgba(244, 63, 94, 0.14);
  --font-display: 'Space Grotesk', sans-serif;
  --font-sans:    'Inter', sans-serif;
  --font-mono:    'JetBrains Mono', monospace;
}

/* Base Canvas */
html { color-scheme: dark !important; }
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
  background:
    radial-gradient(900px 420px at 50% -10%, rgba(99,102,241,0.14), transparent 65%),
    radial-gradient(700px 360px at 85% 0%, rgba(34,211,238,0.08), transparent 60%),
    var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--font-sans) !important;
}

header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] {
  background: transparent !important;
}
#MainMenu, footer, .stDeployButton { display: none !important; }

.block-container {
  max-width: 980px !important;
  padding: 1.1rem 1.8rem 7.5rem !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--bg-sidebar) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div {
  padding: 1rem 0.75rem 1.5rem !important;
}
section[data-testid="stSidebar"] * {
  color: var(--text-dim);
}

.sb-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.2rem 0.25rem 0.9rem;
}
.sb-brand-icon {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: linear-gradient(135deg, var(--indigo), var(--cyan));
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.15rem;
  color: #0B0D12 !important;
  font-weight: 800;
  box-shadow: 0 6px 20px rgba(99,102,241,0.35);
}
.sb-brand-name {
  font-family: var(--font-display);
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--text) !important;
  letter-spacing: -0.02em;
  line-height: 1.1;
}
.sb-brand-tag {
  font-family: var(--font-mono);
  font-size: 0.6rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--cyan) !important;
  margin-top: 0.18rem;
}

.sb-section-lbl {
  font-family: var(--font-mono);
  font-size: 0.6rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--text-muted) !important;
  margin: 0.8rem 0 0.35rem 0.2rem;
}

/* Status Pill */
.sb-status {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.28rem 0.72rem;
  border-radius: 999px;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  font-weight: 500;
  border: 1px solid var(--border-hi);
  background: var(--surface);
  color: var(--text-dim);
}
.sb-dot-on  { width: 7px; height: 7px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
.sb-dot-off { width: 7px; height: 7px; border-radius: 50%; background: var(--rose); box-shadow: 0 0 8px var(--rose); }

/* Hero Bar */
.sb-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.85rem 1.15rem;
  background: rgba(20,24,33,0.78);
  border: 1px solid var(--border);
  border-radius: 16px;
  backdrop-filter: blur(12px);
  margin-bottom: 1rem;
}
.sb-topbar-title {
  font-family: var(--font-display);
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.02em;
  margin: 0;
}
.sb-topbar-sub {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--text-muted);
  margin-top: 0.15rem;
}

/* Segmented Radio Nav */
div[data-testid="stRadio"] > div {
  flex-direction: row !important;
  gap: 0.4rem !important;
  background: var(--surface);
  padding: 0.3rem;
  border-radius: 12px;
  border: 1px solid var(--border);
  width: fit-content;
}
div[data-testid="stRadio"] label {
  background: transparent !important;
  padding: 0.38rem 0.95rem !important;
  border-radius: 9px !important;
  cursor: pointer !important;
  margin: 0 !important;
  transition: all 0.15s ease !important;
}
div[data-testid="stRadio"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(99,102,241,0.28), rgba(34,211,238,0.18)) !important;
  border: 1px solid rgba(99,102,241,0.45) !important;
}
div[data-testid="stRadio"] label p {
  font-size: 0.8rem !important;
  font-weight: 600 !important;
  color: var(--text-dim) !important;
}
div[data-testid="stRadio"] label:has(input:checked) p {
  color: var(--text) !important;
}
div[data-testid="stRadio"] input[type="radio"] {
  display: none !important;
}

/* Buttons */
.stButton > button {
  background: var(--surface) !important;
  color: var(--text-dim) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  font-family: var(--font-sans) !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  transition: all 0.16s ease !important;
}
.stButton > button:hover {
  background: var(--surface-2) !important;
  color: var(--text) !important;
  border-color: var(--border-hi) !important;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--indigo), #4F46E5) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(129,140,248,0.4) !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 16px rgba(99,102,241,0.28) !important;
}
.stButton > button[kind="primary"]:hover {
  filter: brightness(1.08);
  border-color: var(--cyan) !important;
}
.stDownloadButton > button {
  background: var(--surface-2) !important;
  color: var(--cyan) !important;
  border: 1px solid rgba(34,211,238,0.3) !important;
  border-radius: 10px !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
}
.stDownloadButton > button:hover {
  background: var(--cyan-soft) !important;
}

/* Inputs & Selectboxes */
[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] > div > div > input,
[data-testid="stTextArea"] textarea {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
}
[data-testid="stTextInput"] > div > div > input:focus,
[data-testid="stSelectbox"] > div > div:focus-within {
  border-color: var(--cyan) !important;
  box-shadow: 0 0 0 2px rgba(34,211,238,0.16) !important;
}

/* Chat Input */
div[data-testid="stBottom"],
div[data-testid="stBottomBlockContainer"],
div[data-testid="stBottom"] > div {
  background: linear-gradient(to top, var(--bg) 72%, transparent) !important;
}
div[data-testid="stBottomBlockContainer"] {
  max-width: 980px !important;
  padding: 0.8rem 1.8rem 1.2rem !important;
}
[data-testid="stChatInput"] {
  background: var(--surface) !important;
  border: 1px solid var(--border-hi) !important;
  border-radius: 16px !important;
  box-shadow: 0 10px 30px rgba(0,0,0,0.45) !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--cyan) !important;
  box-shadow: 0 0 0 3px rgba(34,211,238,0.12), 0 10px 30px rgba(0,0,0,0.5) !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--text) !important;
  font-size: 0.92rem !important;
}
[data-testid="stChatInput"] button {
  background: linear-gradient(135deg, var(--indigo), var(--cyan)) !important;
  border-radius: 11px !important;
}
[data-testid="stChatInput"] button svg { fill: #0B0D12 !important; }

/* Welcome Hero */
.sb-hero {
  text-align: center;
  padding: 2.6rem 1.5rem 1.6rem;
  border: 1px solid var(--border);
  border-radius: 20px;
  background: linear-gradient(180deg, rgba(26,32,44,0.65), rgba(20,24,33,0.45));
  margin-bottom: 1.25rem;
}
.sb-hero-orb {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 60px;
  height: 60px;
  border-radius: 18px;
  background: linear-gradient(135deg, var(--indigo), var(--cyan));
  color: #0B0D12;
  font-size: 1.8rem;
  font-weight: 800;
  margin-bottom: 1rem;
  box-shadow: 0 0 40px rgba(34,211,238,0.22);
}
.sb-hero h2 {
  font-family: var(--font-display) !important;
  font-size: 1.85rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.03em;
  color: var(--text) !important;
  margin: 0 0 0.5rem !important;
}
.sb-hero p {
  color: var(--text-dim) !important;
  font-size: 0.92rem;
  max-width: 540px;
  margin: 0 auto;
  line-height: 1.6;
}
.sb-pill-row {
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 1.1rem;
}
.sb-feature-pill {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  padding: 0.25rem 0.7rem;
  border-radius: 999px;
  background: var(--surface-2);
  border: 1px solid var(--border-hi);
  color: var(--text-dim);
}

/* Structured Prompt Card (User) */
.sb-prompt-card {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  background: var(--surface-2);
  border: 1px solid var(--border-hi);
  border-left: 3px solid var(--indigo);
  border-radius: 12px;
  padding: 0.85rem 1.1rem;
  margin: 1rem 0 0.55rem;
}
.sb-prompt-text {
  color: var(--text);
  font-size: 0.94rem;
  font-weight: 500;
  line-height: 1.5;
  white-space: pre-wrap;
}
.sb-prompt-ts {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  color: var(--text-muted);
  white-space: nowrap;
  padding-top: 0.15rem;
}

/* Structured Answer Card (Assistant) */
.sb-answer-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 0.95rem 1.15rem;
  margin-bottom: 0.45rem;
  box-shadow: 0 4px 20px rgba(0,0,0,0.22);
}
.sb-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  padding-bottom: 0.65rem;
  margin-bottom: 0.7rem;
  border-bottom: 1px solid var(--border);
}
.sb-card-head-left { display: flex; align-items: center; gap: 0.5rem; }
.sb-card-head-right {
  font-family: var(--font-mono);
  font-size: 0.64rem;
  color: var(--text-muted);
}
.sb-ai-dot { color: var(--cyan); font-size: 0.95rem; }
.sb-ai-name {
  font-family: var(--font-display);
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--text);
}
.sb-card-body {
  color: #E2E8F0;
  font-size: 0.92rem;
  line-height: 1.7;
  white-space: pre-wrap;
  word-break: break-word;
}
.sb-card-body strong { color: #FFFFFF; font-weight: 600; }
.sb-card-body code {
  background: var(--surface-3);
  border: 1px solid var(--border-hi);
  color: var(--cyan);
  padding: 0.1rem 0.38rem;
  border-radius: 6px;
  font-family: var(--font-mono);
  font-size: 0.82rem;
}
.sb-card-body pre {
  background: #090B10;
  border: 1px solid var(--border-hi);
  border-radius: 10px;
  padding: 0.9rem 1rem;
  overflow-x: auto;
  margin: 0.65rem 0;
}
.sb-card-body pre code {
  background: transparent;
  border: none;
  padding: 0;
  color: #A5F3FC;
}

/* Route Badges */
.sb-badge {
  font-family: var(--font-mono);
  font-size: 0.62rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 0.16rem 0.55rem;
  border-radius: 999px;
}
.badge-rag     { background: var(--cyan-soft); color: var(--cyan); border: 1px solid rgba(34,211,238,0.28); }
.badge-table   { background: var(--amber-soft); color: var(--amber); border: 1px solid rgba(245,158,11,0.28); }
.badge-summary { background: var(--indigo-soft); color: #A5B4FC; border: 1px solid rgba(99,102,241,0.35); }
.badge-full    { background: var(--emerald-soft); color: var(--emerald); border: 1px solid rgba(16,185,129,0.3); }
.badge-chat    { background: var(--surface-3); color: var(--text-dim); border: 1px solid var(--border-hi); }

/* Citations */
.sb-cites {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-top: 0.85rem;
  padding-top: 0.65rem;
  border-top: 1px solid var(--border);
}
.sb-cite {
  font-family: var(--font-mono);
  font-size: 0.67rem;
  color: var(--cyan);
  background: var(--cyan-soft);
  border: 1px solid rgba(34,211,238,0.22);
  padding: 0.2rem 0.58rem;
  border-radius: 8px;
}

/* Thinking pulse */
.sb-thinking {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  font-family: var(--font-mono);
  font-size: 0.78rem;
  color: var(--cyan);
  padding: 0.25rem 0;
}
.sb-pulse {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--cyan);
  animation: sbpulse 1.2s ease-in-out infinite;
}
@keyframes sbpulse {
  0%, 100% { transform: scale(0.75); opacity: 0.45; }
  50%      { transform: scale(1.2);  opacity: 1; }
}

/* Metric & Doc Cards */
.sb-kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.15rem;
  margin-bottom: 0.8rem;
}
.sb-kpi-val {
  font-family: var(--font-display);
  font-size: 1.75rem;
  font-weight: 700;
  color: var(--text);
  line-height: 1.1;
}
.sb-kpi-lbl {
  font-family: var(--font-mono);
  font-size: 0.64rem;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--text-muted);
  margin-top: 0.25rem;
}
.sb-doc-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  margin-bottom: 0.6rem;
}
.sb-doc-ext {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 0.62rem;
  font-weight: 700;
  padding: 0.16rem 0.5rem;
  border-radius: 6px;
  background: var(--indigo-soft);
  color: #A5B4FC;
  border: 1px solid rgba(99,102,241,0.3);
  margin-bottom: 0.45rem;
}
.sb-doc-name {
  font-weight: 600;
  color: var(--text);
  font-size: 0.9rem;
  word-break: break-word;
  margin-bottom: 0.35rem;
}
.sb-doc-meta {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--text-muted);
}

/* File Uploader */
[data-testid="stFileUploader"] {
  background: var(--surface) !important;
  border: 1.5px dashed var(--border-hi) !important;
  border-radius: 14px !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--cyan) !important;
}

/* Expander */
[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}

hr { border-color: var(--border) !important; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "conv_id": None,
    "messages": [],
    "pending_input": None,
    "model": DEFAULT_MODEL,
    "style": "Balanced",
    "source_filter": None,
    "last_doc": "",
    "regenerate": False,
    "feedback": {},
    "nav_view": "💬 Chat",
    "show_copy_idx": None,
    "last_uploaded_sigs": [],
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

db = load_db()
ollama_online, installed_models = check_ollama()
if st.session_state["model"] not in installed_models:
    st.session_state["model"] = installed_models[0]

if st.session_state["conv_id"] is None:
    existing_convs = list_conversations()
    if existing_convs:
        cdata = load_conversation(existing_convs[0]["id"])
        if cdata:
            st.session_state["conv_id"] = cdata["id"]
            st.session_state["messages"] = cdata.get("messages", [])
            st.session_state["source_filter"] = cdata.get("source_filter")
    else:
        st.session_state["conv_id"] = new_conversation()
        st.session_state["messages"] = []


def save_current() -> None:
    cid = st.session_state["conv_id"]
    if not cid:
        return
    existing = load_conversation(cid) or {}
    existing.update({
        "id": cid,
        "messages": st.session_state["messages"],
        "source_filter": st.session_state["source_filter"],
        "created": existing.get("created", datetime.now().isoformat()),
        "title": existing.get("title", "New Chat"),
        "pinned": existing.get("pinned", False),
    })
    first_user = next((m for m in st.session_state["messages"] if m.get("role") == "user"), None)
    if first_user and existing.get("title") == "New Chat":
        existing["title"] = auto_title(first_user["content"])
    save_conversation(cid, existing)


def switch_conversation(conv_id: str) -> None:
    save_current()
    cdata = load_conversation(conv_id)
    if cdata:
        st.session_state["conv_id"] = conv_id
        st.session_state["messages"] = cdata.get("messages", [])
        st.session_state["source_filter"] = cdata.get("source_filter")
        st.session_state["pending_input"] = None
        st.session_state["show_copy_idx"] = None


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
sources = get_all_sources(db)

with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <div class="sb-brand-icon">◈</div>
      <div>
        <div class="sb-brand-name">SecondBrain</div>
        <div class="sb-brand-tag">Obsidian Neural Workspace</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("＋  New Conversation", use_container_width=True, type="primary"):
        save_current()
        st.session_state["conv_id"] = new_conversation()
        st.session_state["messages"] = []
        st.session_state["pending_input"] = None
        st.session_state["source_filter"] = None
        st.session_state["show_copy_idx"] = None
        st.session_state["nav_view"] = "💬 Chat"
        st.rerun()

    st.markdown('<div class="sb-section-lbl">Engine & Style</div>', unsafe_allow_html=True)
    st.session_state["model"] = st.selectbox(
        "Model",
        installed_models,
        index=installed_models.index(st.session_state["model"]),
        label_visibility="collapsed",
    )
    st.session_state["style"] = st.select_slider(
        "Response Style",
        options=list(STYLE_PRESETS.keys()),
        value=st.session_state["style"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="sb-section-lbl">Document Scope</div>', unsafe_allow_html=True)
    if sources:
        scope_opts = ["All Documents"] + sources
        cur_sf = st.session_state.get("source_filter")
        scope_idx = (sources.index(cur_sf) + 1) if cur_sf in sources else 0
        chosen_scope = st.selectbox(
            "Scope", scope_opts, index=scope_idx, label_visibility="collapsed", key="sb_scope_select"
        )
        st.session_state["source_filter"] = None if chosen_scope == "All Documents" else chosen_scope
    else:
        st.caption("Upload files in Documents tab")

    st.divider()

    st.markdown('<div class="sb-section-lbl">Conversations</div>', unsafe_allow_html=True)
    conv_search = st.text_input(
        "Search chats",
        placeholder="Filter conversations…",
        label_visibility="collapsed",
        key="conv_search_input",
    )
    filtered_convs = list_conversations(conv_search)
    cur_cid = st.session_state["conv_id"]

    if filtered_convs:
        for group_name, items in group_conversations(filtered_convs).items():
            st.markdown(f'<div class="sb-section-lbl">{html.escape(group_name)}</div>', unsafe_allow_html=True)
            for c in items:
                is_active = c["id"] == cur_cid
                prefix = "★ " if c["pinned"] else ("▸ " if is_active else "")
                col_a, col_b, col_c = st.columns([6, 1.3, 1.3])
                with col_a:
                    if st.button(
                        f"{prefix}{c['title']}",
                        key=f"conv_{c['id']}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                    ):
                        switch_conversation(c["id"])
                        st.session_state["nav_view"] = "💬 Chat"
                        st.rerun()
                with col_b:
                    if st.button("★" if c["pinned"] else "☆", key=f"pin_{c['id']}", help="Pin / Unpin"):
                        data = load_conversation(c["id"])
                        if data:
                            data["pinned"] = not data.get("pinned", False)
                            save_conversation(c["id"], data)
                            st.rerun()
                with col_c:
                    if st.button("×", key=f"del_{c['id']}", help="Delete"):
                        delete_conversation(c["id"])
                        if c["id"] == cur_cid:
                            rem = [x for x in list_conversations() if x["id"] != c["id"]]
                            if rem:
                                switch_conversation(rem[0]["id"])
                            else:
                                st.session_state["conv_id"] = new_conversation()
                                st.session_state["messages"] = []
                        st.rerun()
    else:
        st.caption("No matching conversations")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TOP BAR & NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
cur_conv = load_conversation(st.session_state["conv_id"]) or {}
current_title = cur_conv.get("title", "New Chat")
status_dot = "sb-dot-on" if ollama_online else "sb-dot-off"
status_txt = f"Online · {st.session_state['model']}" if ollama_online else "Ollama Offline"
scope_txt = st.session_state["source_filter"] or f"All files ({len(sources)})"

st.markdown(f"""
<div class="sb-topbar">
  <div>
    <div class="sb-topbar-title">{html.escape(current_title)}</div>
    <div class="sb-topbar-sub">Scope: {html.escape(scope_txt)} · Style: {html.escape(st.session_state['style'])}</div>
  </div>
  <div class="sb-status">
    <span class="{status_dot}"></span>
    <span>{html.escape(status_txt)}</span>
  </div>
</div>
""", unsafe_allow_html=True)

nav_col, act_col = st.columns([3, 2])
with nav_col:
    view = st.radio(
        "Navigation",
        ["💬 Chat", "📚 Documents", "📊 Analytics"],
        horizontal=True,
        label_visibility="collapsed",
        key="nav_view",
    )
with act_col:
    if view == "💬 Chat" and st.session_state["messages"]:
        c_exp1, c_exp2, c_ren = st.columns([1, 1, 1])
        with c_exp1:
            st.download_button(
                "↓ MD",
                data=export_chat_md(st.session_state["messages"], current_title),
                file_name=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', current_title)[:32]}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with c_exp2:
            st.download_button(
                "↓ JSON",
                data=json.dumps(cur_conv, indent=2, default=str),
                file_name=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', current_title)[:32]}.json",
                mime="application/json",
                use_container_width=True,
            )
        with c_ren:
            with st.popover("✎", use_container_width=True):
                new_t = st.text_input("Rename chat", value=current_title, key="rename_box")
                if st.button("Save Title", type="primary", use_container_width=True):
                    if new_t.strip():
                        cur_conv["title"] = new_t.strip()[:60]
                        save_conversation(st.session_state["conv_id"], cur_conv)
                        st.rerun()

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  VIEW 1: CHAT
# ══════════════════════════════════════════════════════════════════════════════
if view == "💬 Chat":
    model = st.session_state["model"]
    style = st.session_state["style"]

    # Active filter banner
    if st.session_state["source_filter"]:
        fc1, fc2 = st.columns([6, 1])
        with fc1:
            st.info(f"Filtering answers to **{st.session_state['source_filter']}**")
        with fc2:
            if st.button("Clear", use_container_width=True):
                st.session_state["source_filter"] = None
                st.rerun()

    # Handle regenerate
    if st.session_state.get("regenerate"):
        st.session_state["regenerate"] = False
        msgs = st.session_state["messages"]
        if msgs and msgs[-1].get("role") == "assistant":
            msgs.pop()
        last_u = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
        if last_u:
            st.session_state["pending_input"] = last_u["content"]

    user_input = st.chat_input(
        placeholder="Ask anything about your documents… (tip: use @filename to target one file)",
    )
    if user_input and user_input.strip():
        q = user_input.strip()
        clean_q, mentioned_src = parse_at_mention(q, sources)
        if mentioned_src:
            st.session_state["source_filter"] = mentioned_src
            q = clean_q
        st.session_state["messages"].append({
            "role": "user",
            "content": q,
            "timestamp": datetime.now().strftime("%H:%M"),
        })
        st.session_state["pending_input"] = q

    messages = st.session_state["messages"]
    pending = st.session_state.get("pending_input")
    feedback = st.session_state.get("feedback", {})

    if not messages:
        st.markdown("""
        <div class="sb-hero">
          <div class="sb-hero-orb">◈</div>
          <h2>Your Offline Document Intelligence</h2>
          <p>
            Search, summarize, and analyze PDFs, Word docs, text files, CSVs, and Excel
            spreadsheets privately on your machine with local LLMs.
          </p>
          <div class="sb-pill-row">
            <span class="sb-feature-pill">🔒 100% Local</span>
            <span class="sb-feature-pill">📄 PDF · DOCX · TXT · CSV · XLSX</span>
            <span class="sb-feature-pill">⚡ Live Streaming</span>
            <span class="sb-feature-pill">🎯 @filename Targeting</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        suggestions = [
            ("📝", "Summarize the key points", "Summarize the document"),
            ("📊", "Analyze table data", "Show all important data from tables"),
            ("🔍", "Extract main findings", "What are the main findings and conclusions?"),
            ("💡", "Action items & takeaways", "List the key takeaways and action items"),
            ("📈", "Spot trends & metrics", "Identify important numbers, metrics, and trends"),
            ("🗂", "Compare topics", "What topics are covered across the document?"),
        ]
        cols = st.columns(3)
        for i, (icon, short, prompt_txt) in enumerate(suggestions):
            with cols[i % 3]:
                if st.button(f"{icon}  {short}", key=f"sug_{i}", use_container_width=True):
                    st.session_state["messages"].append({
                        "role": "user",
                        "content": prompt_txt,
                        "timestamp": datetime.now().strftime("%H:%M"),
                    })
                    st.session_state["pending_input"] = prompt_txt
                    st.rerun()
    else:
        if pending and messages and messages[-1].get("role") == "user" and messages[-1].get("content") == pending:
            history_slice = messages[:-1]
        else:
            history_slice = messages
            pending = None

        for i, msg in enumerate(history_slice):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            ts = msg.get("timestamp", "")
            if role == "user":
                st.markdown(f"""
                <div class="sb-prompt-card">
                  <div class="sb-prompt-text">{html.escape(content)}</div>
                  <div class="sb-prompt-ts">{html.escape(ts)}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                lbl = msg.get("label", "Answer")
                b_cls = msg.get("badge_class") or badge_class_for_label(lbl)
                st.markdown(
                    make_assistant_card_html(
                        content, lbl, b_cls, msg.get("sources", []), ts, msg.get("model", model)
                    ),
                    unsafe_allow_html=True,
                )
                msg_id = f"msg_{i}"
                is_last = (not pending and i == len(history_slice) - 1)
                cols_act = st.columns([1, 1, 1.4, 2, 6])
                with cols_act[0]:
                    cur_fb = feedback.get(msg_id)
                    if st.button("👍✓" if cur_fb == "up" else "👍", key=f"up_{msg_id}", help="Helpful"):
                        st.session_state["feedback"][msg_id] = "up"
                        st.rerun()
                with cols_act[1]:
                    cur_fb = feedback.get(msg_id)
                    if st.button("👎✓" if cur_fb == "down" else "👎", key=f"dn_{msg_id}", help="Not helpful"):
                        st.session_state["feedback"][msg_id] = "down"
                        st.rerun()
                with cols_act[2]:
                    if st.button("📋 Copy", key=f"cp_{msg_id}", help="Show copyable text"):
                        st.session_state["show_copy_idx"] = None if st.session_state["show_copy_idx"] == i else i
                        st.rerun()
                with cols_act[3]:
                    if is_last and st.button("🔄 Regenerate", key=f"rg_{msg_id}"):
                        st.session_state["regenerate"] = True
                        st.rerun()
                if st.session_state.get("show_copy_idx") == i:
                    st.code(content, language=None)

        if pending:
            st.session_state["pending_input"] = None
            ts_now = datetime.now().strftime("%H:%M")
            st.markdown(f"""
            <div class="sb-prompt-card">
              <div class="sb-prompt-text">{html.escape(pending)}</div>
              <div class="sb-prompt-ts">{html.escape(ts_now)}</div>
            </div>
            """, unsafe_allow_html=True)

            history_for_llm = [
                {"role": m["role"], "content": m["content"]}
                for m in messages[:-1]
                if m.get("role") in ("user", "assistant")
            ]

            resp_ph = st.empty()
            resp_ph.markdown("""
            <div class="sb-answer-card">
              <div class="sb-thinking"><span class="sb-pulse"></span><span>Analyzing documents & generating answer…</span></div>
            </div>
            """, unsafe_allow_html=True)

            route = route_question(pending, st.session_state.get("source_filter"), db, model, style)
            label = route["label"]
            b_cls = route.get("badge_class", "badge-chat")
            sources_meta = [d.metadata if hasattr(d, "metadata") else d for d in route.get("sources", [])]

            if route["mode"] == "direct":
                answer = route["answer"]
                resp_ph.markdown(
                    make_assistant_card_html(answer, label, b_cls, sources_meta, ts_now, model),
                    unsafe_allow_html=True,
                )
            else:
                answer = ""
                for tok in stream_ollama(
                    route["system"],
                    history_for_llm,
                    route["user_msg"],
                    model,
                    route.get("num_predict", 1024),
                    style,
                ):
                    answer += tok
                    resp_ph.markdown(
                        make_assistant_card_html(answer + "▌", label, b_cls, sources_meta, ts_now, model),
                        unsafe_allow_html=True,
                    )
                resp_ph.markdown(
                    make_assistant_card_html(answer, label, b_cls, sources_meta, ts_now, model),
                    unsafe_allow_html=True,
                )

            st.session_state["messages"].append({
                "role": "assistant",
                "content": answer,
                "label": label,
                "badge_class": b_cls,
                "sources": sources_meta,
                "timestamp": datetime.now().strftime("%H:%M"),
                "model": model,
            })
            save_current()
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  VIEW 2: DOCUMENTS LIBRARY
# ══════════════════════════════════════════════════════════════════════════════
elif view == "📚 Documents":
    st.markdown("### Upload Documents")
    st.caption("Supports **PDF, TXT, DOCX, CSV, and XLSX**. Drop multiple files at once.")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_files:
        new_sigs = []
        for uf in uploaded_files:
            sig = (uf.name, uf.size)
            new_sigs.append(sig)
            if sig in st.session_state["last_uploaded_sigs"]:
                continue
            save_path = KB_DIR / uf.name
            save_path.write_bytes(uf.read())
            st.session_state["last_doc"] = str(save_path)
            with st.spinner(f"Indexing {uf.name}…"):
                res = ingest_file(str(save_path), db)
            if res["status"] == "ok":
                st.success(f"Indexed **{res['source']}** ({res['text']} text chunks, {res['tables']} tables)")
            elif res["status"] == "exists":
                st.info(f"Already indexed: **{res['source']}**")
            elif res["status"] == "empty":
                st.warning(f"No readable content extracted from **{res['source']}**")
            else:
                st.error(f"Failed to index **{res['source']}**: {res.get('error', 'unknown error')}")
        st.session_state["last_uploaded_sigs"] = list(set(st.session_state["last_uploaded_sigs"] + new_sigs))
        sources = get_all_sources(db)

    st.divider()
    st.markdown(f"### Indexed Library ({len(sources)})")

    if not sources:
        st.info("No documents indexed yet. Upload one above to get started.")
    else:
        grid_cols = st.columns(3)
        for idx, src in enumerate(sources):
            stats = get_source_stats(db, src)
            with grid_cols[idx % 3]:
                st.markdown(f"""
                <div class="sb-doc-card">
                  <div class="sb-doc-ext">{html.escape(stats['ext'])}</div>
                  <div class="sb-doc-name">{html.escape(src)}</div>
                  <div class="sb-doc-meta">{stats['text']} chunks · {stats['tables']} tables</div>
                </div>
                """, unsafe_allow_html=True)
                b1, b2, b3 = st.columns([2, 2, 1])
                with b1:
                    if st.button("Chat", key=f"doc_chat_{src}", use_container_width=True):
                        st.session_state["source_filter"] = src
                        st.session_state["nav_view"] = "💬 Chat"
                        st.rerun()
                with b2:
                    if st.button("Summarize", key=f"doc_sum_{src}", use_container_width=True):
                        st.session_state["source_filter"] = src
                        st.session_state["messages"].append({
                            "role": "user",
                            "content": f"Summarize {src}",
                            "timestamp": datetime.now().strftime("%H:%M"),
                        })
                        st.session_state["pending_input"] = f"Summarize {src}"
                        st.session_state["nav_view"] = "💬 Chat"
                        st.rerun()
                with b3:
                    if st.button("🗑", key=f"doc_del_{src}", help="Remove from index", use_container_width=True):
                        if delete_source(db, src):
                            if st.session_state["source_filter"] == src:
                                st.session_state["source_filter"] = None
                            st.rerun()

        st.divider()
        st.markdown("### Chunk & Table Inspector")
        inspect_src = st.selectbox("Select a document to inspect", sources, key="inspect_select")
        if inspect_src:
            preview = get_source_preview(db, inspect_src)
            st.caption(f"Showing {min(len(preview), 15)} of {len(preview)} indexed entries")
            for idx, item in enumerate(preview[:15]):
                icon = "📊 Table" if item["type"] == "table" else "📝 Text"
                with st.expander(f"{icon} · Entry {idx + 1} (Page/Sheet {item['page']})", expanded=(idx == 0)):
                    if item["type"] == "table":
                        try:
                            st.dataframe(pd.read_csv(io.StringIO(item["content"])), use_container_width=True)
                        except Exception:
                            st.code(item["content"])
                    else:
                        st.write(item["content"])


# ══════════════════════════════════════════════════════════════════════════════
#  VIEW 3: ANALYTICS & INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
else:
    all_convs = list_conversations()
    per_doc_stats = [{"Document": s, **get_source_stats(db, s)} for s in sources]
    total_chunks = sum(d["text"] for d in per_doc_stats)
    total_tables = sum(d["tables"] for d in per_doc_stats)
    total_msgs = sum(c["msg_count"] for c in all_convs)

    k1, k2, k3, k4 = st.columns(4)
    for col, val, lbl in [
        (k1, len(sources), "Documents"),
        (k2, total_chunks, "Text Chunks"),
        (k3, total_tables, "Extracted Tables"),
        (k4, total_msgs, "User Queries"),
    ]:
        with col:
            st.markdown(
                f'<div class="sb-kpi"><div class="sb-kpi-val">{val}</div><div class="sb-kpi-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    if per_doc_stats:
        c_left, c_right = st.columns([3, 2])
        with c_left:
            st.markdown("### Chunks by Document")
            df_docs = pd.DataFrame(per_doc_stats).set_index("Document")[["text", "tables"]]
            df_docs.columns = ["Text Chunks", "Tables"]
            st.bar_chart(df_docs, use_container_width=True)
        with c_right:
            st.markdown("### File Types")
            ext_counts = pd.Series([d["ext"] for d in per_doc_stats]).value_counts()
            st.bar_chart(ext_counts, use_container_width=True)

    st.divider()
    st.markdown("### Ollama Engine & Data")
    e1, e2 = st.columns(2)
    with e1:
        if ollama_online:
            st.success(f"Connected to `{OLLAMA_BASE}`")
        else:
            st.error(f"Cannot reach `{OLLAMA_BASE}`. Run `ollama serve`.")
        st.write("**Installed models:**", ", ".join(f"`{m}`" for m in installed_models))
    with e2:
        st.download_button(
            "↓ Export All Conversations (JSON)",
            data=export_all_conversations_json(),
            file_name="secondbrain_conversations.json",
            mime="application/json",
            use_container_width=True,
        )
        if st.button("↻ Refresh Ollama Status", use_container_width=True):
            check_ollama.clear()
            st.rerun()
