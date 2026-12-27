"""
SecondBrain FastAPI Backend
Exposes REST + SSE streaming endpoints for the React/TypeScript frontend.
Reuses the existing ChromaDB collection (`second_brain`), `./knowledge_base`,
and `./conversations` storage.
"""
from __future__ import annotations

import io
import json
import os
import re
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

# Force offline mode for cached HuggingFace embedding models so requests
# never hang or fail with httpx closed-client errors in offline environments.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd
import pdfplumber
import requests
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

warnings.filterwarnings("ignore")

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    from openpyxl import load_workbook
except ImportError:
    load_workbook = None

# ── Paths & Config ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = str(ROOT_DIR / "second_brain_db")
KB_DIR = ROOT_DIR / "knowledge_base"
KB_DIR.mkdir(exist_ok=True)
CONVERSATIONS_DIR = ROOT_DIR / "conversations"
CONVERSATIONS_DIR.mkdir(exist_ok=True)

DEFAULT_MODEL = "gemma3:1b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_BASE = "http://localhost:11434"
OLLAMA_GEN = f"{OLLAMA_BASE}/api/generate"
OLLAMA_CHAT = f"{OLLAMA_BASE}/api/chat"
OLLAMA_TAGS = f"{OLLAMA_BASE}/api/tags"
K_CHUNKS = 6
SUPPORTED_EXTS = {".pdf", ".txt", ".docx", ".csv", ".xlsx"}

STYLE_PRESETS = {
    "Precise": {"temperature": 0.2, "top_p": 0.7, "top_k": 15},
    "Balanced": {"temperature": 0.5, "top_p": 0.85, "top_k": 25},
    "Creative": {"temperature": 0.85, "top_p": 0.95, "top_k": 40},
}

app = FastAPI(title="SecondBrain API", version="4.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singleton for embeddings + ChromaDB
_embeddings = None
_db = None


def get_db() -> Chroma:
    global _embeddings, _db
    if _db is None:
        try:
            _embeddings = HuggingFaceEmbeddings(
                model_name=EMBED_MODEL,
                model_kwargs={"device": "cpu", "local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception:
            os.environ["HF_HUB_OFFLINE"] = "0"
            os.environ["TRANSFORMERS_OFFLINE"] = "0"
            _embeddings = HuggingFaceEmbeddings(
                model_name=EMBED_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        try:
            _db = Chroma(
                collection_name="second_brain",
                embedding_function=_embeddings,
                persist_directory=CHROMA_DIR,
            )
            # Probe collection metadata to detect legacy ChromaDB schema mismatches
            _db.get(limit=1)
        except Exception:
            fallback_dir = str(ROOT_DIR / "second_brain_db_v2")
            _db = Chroma(
                collection_name="second_brain",
                embedding_function=_embeddings,
                persist_directory=fallback_dir,
            )
    return _db


# ── Conversation Helpers ──────────────────────────────────────────────────────
def _conv_path(conv_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", conv_id)
    return CONVERSATIONS_DIR / f"{safe}.json"


def _load_conv(conv_id: str) -> dict | None:
    p = _conv_path(conv_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_conv(conv_id: str, data: dict) -> None:
    _conv_path(conv_id).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _auto_title(text: str) -> str:
    words = text.strip().split()[:7]
    title = " ".join(words)
    return (title[:44] + "…") if len(title) > 44 else (title or "New Chat")


def _list_convs(q: str = "") -> list[dict]:
    needle = q.strip().lower()
    items = []
    for f in sorted(CONVERSATIONS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            title = d.get("title", "New Chat")
            if needle and needle not in title.lower():
                if not any(needle in str(m.get("content", "")).lower() for m in d.get("messages", [])):
                    continue
            items.append({
                "id": f.stem,
                "title": title,
                "created": d.get("created", ""),
                "pinned": bool(d.get("pinned", False)),
                "source_filter": d.get("source_filter"),
                "msg_count": len([m for m in d.get("messages", []) if m.get("role") == "user"]),
            })
        except Exception:
            continue
    items.sort(key=lambda x: not x["pinned"])
    return items


# ── Document Extraction ───────────────────────────────────────────────────────
def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=650, chunk_overlap=90, separators=["\n\n", "\n", ". ", " "]
    )


def _extract_docs(file_path: Path, source: str) -> tuple[list[Document], list[Document]]:
    ext = file_path.suffix.lower()
    text_docs: list[Document] = []
    table_docs: list[Document] = []
    splitter = _splitter()

    if ext == ".pdf":
        with pdfplumber.open(str(file_path)) as pdf:
            for pg, page in enumerate(pdf.pages):
                txt = (page.extract_text() or "").replace("\x00", "").strip()
                if txt:
                    text_docs.append(Document(
                        page_content=txt,
                        metadata={"source": source, "page": pg, "doc_type": "text", "ext": "PDF"},
                    ))
                for table in page.extract_tables() or []:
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
                raw = file_path.read_text(encoding=enc, errors="ignore").strip()
                break
            except Exception:
                continue
        if raw:
            base = [Document(page_content=raw, metadata={"source": source, "page": 0, "doc_type": "text", "ext": "TXT"})]
            text_docs = splitter.split_documents(base)
            for c in text_docs:
                c.metadata.update({"source": source, "doc_type": "text", "ext": "TXT"})

    elif ext == ".docx" and DocxDocument is not None:
        doc = DocxDocument(str(file_path))
        paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if paras:
            base = [Document(page_content="\n\n".join(paras), metadata={"source": source, "page": 0, "doc_type": "text", "ext": "DOCX"})]
            text_docs = splitter.split_documents(base)
            for c in text_docs:
                c.metadata.update({"source": source, "doc_type": "text", "ext": "DOCX"})
        for idx, tbl in enumerate(doc.tables):
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            if len(rows) >= 2:
                try:
                    csv = pd.DataFrame(rows[1:], columns=rows[0]).to_csv(index=False)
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
        text_docs.append(Document(
            page_content=f"CSV file {source} ({len(df)} rows). Columns: {', '.join(map(str, df.columns))}.\n\n{csv[:1500]}",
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
                    csv = pd.DataFrame(rows[1:], columns=rows[0]).to_csv(index=False)
                except Exception:
                    csv = "\n".join(",".join(r) for r in rows)
                table_docs.append(Document(
                    page_content=csv,
                    metadata={"source": source, "page": s_idx, "doc_type": "table", "ext": "XLSX"},
                ))
                text_docs.append(Document(
                    page_content=f"Sheet {ws.title}:\n{csv[:1500]}",
                    metadata={"source": source, "page": s_idx, "doc_type": "text", "ext": "XLSX"},
                ))

    return text_docs, table_docs


def _full_text(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    try:
        if ext == ".pdf":
            with pdfplumber.open(str(file_path)) as pdf:
                return "\n".join(p.extract_text() or "" for p in pdf.pages).replace("\x00", "").strip()
        if ext == ".txt":
            return file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if ext == ".docx" and DocxDocument is not None:
            return "\n".join(p.text for p in DocxDocument(str(file_path)).paragraphs if p.text.strip())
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


def _all_sources(db: Chroma) -> list[str]:
    try:
        r = db.get(include=["metadatas"])
        return sorted({m["source"] for m in (r.get("metadatas") or []) if m and m.get("source")})
    except Exception:
        return []


def _source_stats(db: Chroma, source: str) -> dict:
    try:
        r = db.get(where={"source": {"$eq": source}}, include=["metadatas"])
        metas = r.get("metadatas") or []
        return {
            "source": source,
            "ext": Path(source).suffix.lstrip(".").upper() or "DOC",
            "text": sum(1 for m in metas if m.get("doc_type") == "text"),
            "tables": sum(1 for m in metas if m.get("doc_type") == "table"),
            "total": len(metas),
        }
    except Exception:
        return {"source": source, "ext": "DOC", "text": 0, "tables": 0, "total": 0}


# ── Routing ───────────────────────────────────────────────────────────────────
def _parse_at_mentions(question: str, sources: list[str]) -> tuple[str, list[str]]:
    mentions = re.findall(r"@(\S+)", question)
    matched: list[str] = []
    clean = question
    for raw in mentions:
        needle = raw.lower()
        for src in sources:
            if needle in src.lower():
                if src not in matched:
                    matched.append(src)
                clean = clean.replace(f"@{raw}", "")
                break
    clean = re.sub(r"\s+", " ", clean).strip()
    return (clean or question), matched


def _chroma_source_filter(active_filters: list[str]) -> dict[str, Any] | None:
    if len(active_filters) == 1:
        return {"source": {"$eq": active_filters[0]}}
    if len(active_filters) > 1:
        return {"source": {"$in": active_filters}}
    return None


def _build_route(question: str, active_filters: list[str], db: Chroma) -> dict[str, Any]:
    q_low = question.lower().strip()
    sources = _all_sources(db)

    def _target_paths() -> list[Path]:
        if active_filters:
            return [KB_DIR / s for s in active_filters if (KB_DIR / s).exists()]
        if sources and (KB_DIR / sources[0]).exists():
            return [KB_DIR / sources[0]]
        return []

    # Summary / Comparison across one or multiple selected docs
    if any(w in q_low for w in ["summarize", "summary", "overview", "what is this", "about this", "main topic", "compare", "comparison", "difference"]):
        paths = _target_paths()
        if paths:
            per_doc_budget = max(1200, 7500 // max(len(paths), 1))
            sections = []
            cites = []
            for tp in paths[:6]:
                txt = _full_text(tp)[:per_doc_budget]
                sections.append(f"=== Document: {tp.name} ===\n{txt}")
                cites.append({"source": tp.name, "page": 0})
            combined = "\n\n".join(sections)
            lbl = "Multi-Doc Analysis" if len(paths) > 1 else "Summary"
            return {
                "label": lbl,
                "system": (
                    "Provide a crisp, well-structured answer with key takeaways, bullet points, "
                    "and comparisons where multiple documents are present.\n\n" + combined
                ),
                "user_msg": question,
                "sources": cites,
                "num_predict": 1200,
            }

    # Full Content
    if any(w in q_low for w in ["full content", "full pdf", "entire document", "whole document", "full text"]):
        paths = _target_paths()
        if paths:
            per_doc_budget = max(1500, 7000 // max(len(paths), 1))
            sections = [f"=== {tp.name} ===\n{_full_text(tp)[:per_doc_budget]}" for tp in paths[:4]]
            return {
                "label": "Full Content",
                "system": "Present the following document content cleanly organized by document and section:\n\n" + "\n\n".join(sections),
                "user_msg": "Present the full document content clearly.",
                "sources": [{"source": tp.name, "page": 0} for tp in paths[:4]],
                "num_predict": 2048,
            }

    # Table Analysis
    num_kws = ["above", "below", "more than", "less than", "greater", "fewer", "at least", "at most", "marks", "grade", "rank", "highest", "lowest", "top", "count", "average", "total", "table", "row", "column"]
    if any(w in q_low for w in num_kws) or re.search(r"\b\d+\b", question):
        try:
            src_where = _chroma_source_filter(active_filters)
            where = (
                {"$and": [src_where, {"doc_type": {"$eq": "table"}}]}
                if src_where
                else {"doc_type": {"$eq": "table"}}
            )
            r = db.get(where=where, include=["documents", "metadatas"])
            tdocs = [Document(page_content=d, metadata=m) for d, m in zip(r.get("documents", []), r.get("metadatas", []))]
        except Exception:
            tdocs = []
        if tdocs:
            blocks, used, total_len = [], [], 0
            for d in tdocs[:6]:
                lines = []
                try:
                    df = pd.read_csv(io.StringIO(d.page_content))
                    lines.append(f"[{d.metadata.get('source', '?')} p.{int(d.metadata.get('page', 0)) + 1}]")
                    for _, row in df.iterrows():
                        lines.append(" | ".join(f"{col}: {row[col]}" for col in df.columns))
                except Exception:
                    lines.append(d.page_content[:2000])
                blk = "\n".join(lines)
                if total_len + len(blk) > 6500 and used:
                    break
                blocks.append(blk)
                used.append({"source": d.metadata.get("source", "?"), "page": int(d.metadata.get("page", 0))})
                total_len += len(blk)
            return {
                "label": "Table Analysis",
                "system": "You are a precise data analyst. Answer accurately using the structured table data below.\n\n" + "\n\n".join(blocks),
                "user_msg": question,
                "sources": used[:4],
                "num_predict": 1024,
            }

    # RAG (single or multi-doc)
    try:
        k_val = max(K_CHUNKS, len(active_filters) * 3) if active_filters else K_CHUNKS
        sk: dict[str, Any] = {"k": min(k_val, 12)}
        src_where = _chroma_source_filter(active_filters)
        if src_where:
            sk["filter"] = src_where
        chunks = db.as_retriever(
            search_type="mmr", search_kwargs={**sk, "fetch_k": min(k_val * 3, 24), "lambda_mult": 0.7}
        ).invoke(question)
    except Exception:
        chunks = []

    if not chunks:
        return {
            "label": "General Chat",
            "system": "You are SecondBrain, a sharp offline AI assistant. Give clear, concise, well-formatted Markdown answers.",
            "user_msg": question,
            "sources": [],
            "num_predict": 1024,
        }

    top_n = min(len(chunks), 6 if len(active_filters) > 1 else 4)
    ctx = "\n---\n".join(
        f"[{d.metadata.get('source', '')} p.{int(d.metadata.get('page', 0)) + 1}]\n{d.page_content[:650]}"
        for d in chunks[:top_n]
    )
    lbl = "Multi-Doc RAG" if len(active_filters) > 1 else "RAG Answer"
    return {
        "label": lbl,
        "system": (
            "You are SecondBrain, a sharp offline document intelligence assistant. "
            "Use the retrieved excerpts below to provide a clear, grounded Markdown answer. "
            "When excerpts come from multiple documents, cite each filename clearly.\n\n"
            f"Context:\n{ctx}"
        ),
        "user_msg": question,
        "sources": [{"source": d.metadata.get("source", "?"), "page": int(d.metadata.get("page", 0))} for d in chunks[:top_n]],
        "num_predict": 1200 if len(active_filters) > 1 else 1024,
    }


# ── Pydantic Models ───────────────────────────────────────────────────────────
class RenameBody(BaseModel):
    title: str


class PinBody(BaseModel):
    pinned: bool


class ScopeBody(BaseModel):
    source_filter: str | None = None


class ChatStreamRequest(BaseModel):
    conversation_id: str
    message: str
    model: str = DEFAULT_MODEL
    style: str = "Balanced"
    source_filter: str | None = None
    source_filters: list[str] | None = None
    regenerate: bool = False


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    online = False
    models = [DEFAULT_MODEL]
    try:
        r = requests.get(OLLAMA_TAGS, timeout=3)
        if r.ok:
            online = True
            fetched = [m["name"] for m in r.json().get("models", [])]
            if fetched:
                models = fetched
    except Exception:
        pass
    return {"ollama_online": online, "ollama_url": OLLAMA_BASE, "models": models}


@app.get("/api/conversations")
def list_conversations(q: str = Query(default="")):
    return {"conversations": _list_convs(q)}


@app.post("/api/conversations")
def create_conversation():
    cid = str(uuid.uuid4())[:8]
    data = {
        "id": cid,
        "title": "New Chat",
        "created": datetime.now().isoformat(),
        "pinned": False,
        "messages": [],
        "source_filter": None,
    }
    _save_conv(cid, data)
    return data


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: str):
    data = _load_conv(conv_id)
    if not data:
        raise HTTPException(404, "Conversation not found")
    return data


@app.patch("/api/conversations/{conv_id}/rename")
def rename_conversation(conv_id: str, body: RenameBody):
    data = _load_conv(conv_id)
    if not data:
        raise HTTPException(404, "Conversation not found")
    data["title"] = body.title.strip()[:80] or "New Chat"
    _save_conv(conv_id, data)
    return data


@app.patch("/api/conversations/{conv_id}/pin")
def pin_conversation(conv_id: str, body: PinBody):
    data = _load_conv(conv_id)
    if not data:
        raise HTTPException(404, "Conversation not found")
    data["pinned"] = body.pinned
    _save_conv(conv_id, data)
    return data


@app.patch("/api/conversations/{conv_id}/scope")
def scope_conversation(conv_id: str, body: ScopeBody):
    data = _load_conv(conv_id)
    if not data:
        raise HTTPException(404, "Conversation not found")
    data["source_filter"] = body.source_filter
    _save_conv(conv_id, data)
    return data


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str):
    p = _conv_path(conv_id)
    if p.exists():
        p.unlink()
    return {"deleted": True, "id": conv_id}


@app.get("/api/documents")
def list_documents():
    db = get_db()
    srcs = _all_sources(db)
    return {"documents": [_source_stats(db, s) for s in srcs]}


@app.post("/api/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    db = get_db()
    existing = set(_all_sources(db))
    results = []
    for uf in files:
        filename = Path(uf.filename or "upload").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTS:
            results.append({"source": filename, "status": "unsupported"})
            continue
        if filename in existing:
            results.append({"status": "exists", **_source_stats(db, filename)})
            continue
        dest = KB_DIR / filename
        dest.write_bytes(await uf.read())
        try:
            t_docs, tb_docs = _extract_docs(dest, filename)
            all_docs = t_docs + tb_docs
            if not all_docs:
                results.append({"source": filename, "status": "empty", "text": 0, "tables": 0, "total": 0})
                continue
            db.add_documents(all_docs)
            existing.add(filename)
            results.append({"source": filename, "status": "ok", "text": len(t_docs), "tables": len(tb_docs), "total": len(all_docs)})
        except Exception as e:
            results.append({"source": filename, "status": "error", "error": str(e)})
    return {"results": results}


@app.get("/api/documents/{source:path}/preview")
def preview_document(source: str):
    db = get_db()
    r = db.get(where={"source": {"$eq": source}}, include=["documents", "metadatas"])
    items = []
    for txt, meta in zip(r.get("documents") or [], r.get("metadatas") or []):
        items.append({
            "type": meta.get("doc_type", "text"),
            "page": int(meta.get("page", 0)) + 1,
            "content": txt,
        })
    items.sort(key=lambda x: (x["type"] != "text", x["page"]))
    return {"source": source, "items": items[:30], "total": len(items)}


@app.delete("/api/documents/{source:path}")
def remove_document(source: str):
    db = get_db()
    r = db.get(where={"source": {"$eq": source}}, include=["metadatas"])
    ids = r.get("ids") or []
    if ids:
        db.delete(ids=ids)
    return {"deleted": True, "source": source}


@app.get("/api/analytics")
def analytics():
    db = get_db()
    srcs = _all_sources(db)
    docs = [_source_stats(db, s) for s in srcs]
    convs = _list_convs()
    ext_counts: dict[str, int] = {}
    for d in docs:
        ext_counts[d["ext"]] = ext_counts.get(d["ext"], 0) + 1
    return {
        "total_documents": len(docs),
        "total_chunks": sum(d["text"] for d in docs),
        "total_tables": sum(d["tables"] for d in docs),
        "total_conversations": len(convs),
        "total_queries": sum(c["msg_count"] for c in convs),
        "documents": docs,
        "by_extension": [{"ext": k, "count": v} for k, v in ext_counts.items()],
    }


@app.get("/api/export/all")
def export_all():
    payload = []
    for f in sorted(CONVERSATIONS_DIR.glob("*.json")):
        try:
            payload.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return {"conversations": payload}


@app.post("/api/chat/stream")
def chat_stream(req: ChatStreamRequest):
    data = _load_conv(req.conversation_id)
    if data is None:
        data = {
            "id": req.conversation_id,
            "title": "New Chat",
            "created": datetime.now().isoformat(),
            "pinned": False,
            "messages": [],
            "source_filter": req.source_filter,
        }

    db = get_db()
    sources = _all_sources(db)
    messages: list[dict] = data.get("messages", [])

    base_filters: list[str] = []
    if req.source_filters:
        base_filters = [s for s in req.source_filters if s in sources]
    elif req.source_filter and req.source_filter in sources:
        base_filters = [req.source_filter]

    if req.regenerate:
        if messages and messages[-1].get("role") == "assistant":
            messages.pop()
        last_u = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if not last_u:
            raise HTTPException(400, "No user message to regenerate")
        clean_q = last_u["content"]
        stored_filters = data.get("source_filters") or ([data["source_filter"]] if data.get("source_filter") else [])
        active_filters = base_filters or stored_filters
    else:
        clean_q, mentioned = _parse_at_mentions(req.message.strip(), sources)
        active_filters = list(dict.fromkeys(base_filters + mentioned))
        data["source_filters"] = active_filters
        data["source_filter"] = active_filters[0] if len(active_filters) == 1 else None
        messages.append({
            "role": "user",
            "content": clean_q,
            "timestamp": datetime.now().strftime("%H:%M"),
        })
        if data.get("title") == "New Chat":
            data["title"] = _auto_title(clean_q)

    data["messages"] = messages
    _save_conv(req.conversation_id, data)

    history_for_llm = [
        {"role": m["role"], "content": m["content"]}
        for m in messages[:-1]
        if m.get("role") in ("user", "assistant")
    ]
    route = _build_route(clean_q, active_filters, db)
    opts = STYLE_PRESETS.get(req.style, STYLE_PRESETS["Balanced"])
    ollama_msgs = [{"role": h["role"], "content": h["content"]} for h in history_for_llm[-6:]]
    ollama_msgs.append({"role": "user", "content": f"{route['system']}\n\n{route['user_msg']}"})

    def event_gen():
        yield f"data: {json.dumps({'type': 'meta', 'label': route['label'], 'sources': route['sources'], 'title': data['title'], 'source_filter': data.get('source_filter'), 'source_filters': active_filters})}\n\n"
        full_answer = []
        try:
            with requests.post(
                OLLAMA_CHAT,
                json={
                    "model": req.model,
                    "messages": ollama_msgs,
                    "stream": True,
                    "options": {
                        **opts,
                        "num_ctx": 4096,
                        "num_predict": route.get("num_predict", 1024),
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
                            full_answer.append(tok)
                            yield f"data: {json.dumps({'type': 'token', 'content': tok})}\n\n"
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except requests.exceptions.ConnectionError:
            err = "❌ Ollama is offline. Start it in your terminal with `ollama serve`."
            full_answer.append(err)
            yield f"data: {json.dumps({'type': 'token', 'content': err})}\n\n"
        except Exception as e:
            err = f"❌ Error: {e}"
            full_answer.append(err)
            yield f"data: {json.dumps({'type': 'token', 'content': err})}\n\n"

        ts_done = datetime.now().strftime("%H:%M")
        data["messages"].append({
            "role": "assistant",
            "content": "".join(full_answer).strip() or "⚠️ Empty response.",
            "label": route["label"],
            "sources": route["sources"],
            "timestamp": ts_done,
            "model": req.model,
        })
        _save_conv(req.conversation_id, data)
        yield f"data: {json.dumps({'type': 'done', 'timestamp': ts_done, 'model': req.model})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ── Serve Built React Frontend (Single-Port Production Mode) ──────────────────
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

if FRONTEND_DIST.exists():
    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404, "API route not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        try:
            candidate.relative_to(FRONTEND_DIST.resolve())
        except ValueError:
            raise HTTPException(403, "Forbidden")
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
