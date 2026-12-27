import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  BarChart3,
  Check,
  Copy,
  Download,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Layers,
  MessageSquare,
  Pencil,
  Pin,
  Plus,
  RefreshCw,
  Search,
  Send,
  Sparkles,
  Table2,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { api } from './api';
import IntroPage from './components/IntroPage';
import type {
  AnalyticsResponse,
  ChatMessage,
  ConversationSummary,
  DocPreviewItem,
  DocStat,
  HealthResponse,
  ResponseStyle,
  ViewTab,
} from './types';

function badgeStyle(label?: string): string {
  const low = (label || '').toLowerCase();
  if (low.includes('summary')) return 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30';
  if (low.includes('table')) return 'bg-amber-500/15 text-amber-300 border-amber-500/30';
  if (low.includes('full')) return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
  if (low.includes('rag')) return 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30';
  return 'bg-slate-700/40 text-slate-300 border-slate-600/40';
}

function groupByDate(convs: ConversationSummary[]) {
  const now = new Date();
  const today = now.toDateString();
  const yest = new Date(now.getTime() - 86400000).toDateString();
  const weekAgo = now.getTime() - 7 * 86400000;

  const groups: Record<string, ConversationSummary[]> = {
    Pinned: [],
    Today: [],
    Yesterday: [],
    'Last 7 Days': [],
    Older: [],
  };
  for (const c of convs) {
    if (c.pinned) {
      groups.Pinned.push(c);
      continue;
    }
    const dt = new Date(c.created);
    const ds = isNaN(dt.getTime()) ? today : dt.toDateString();
    if (ds === today) groups.Today.push(c);
    else if (ds === yest) groups.Yesterday.push(c);
    else if (dt.getTime() >= weekAgo) groups['Last 7 Days'].push(c);
    else groups.Older.push(c);
  }
  return Object.entries(groups).filter(([, list]) => list.length > 0);
}

function downloadFile(name: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function exportChatMd(title: string, messages: ChatMessage[]): string {
  const lines = [`# ${title}\n`, `*Exported from SecondBrain · ${new Date().toLocaleString()}*\n`, '---\n'];
  for (const m of messages) {
    const who = m.role === 'user' ? '**You**' : '**SecondBrain**';
    const lbl = m.label ? ` \`${m.label}\`` : '';
    const ts = m.timestamp ? ` · ${m.timestamp}` : '';
    lines.push(`\n${who}${lbl}${ts}\n\n${m.content}\n`);
  }
  return lines.join('\n');
}

const SUGGESTIONS = [
  { icon: Sparkles, title: 'Summarize key points', prompt: 'Summarize the key points of this document' },
  { icon: Table2, title: 'Analyze tables & numbers', prompt: 'Show and analyze all important data from tables' },
  { icon: Search, title: 'Extract main findings', prompt: 'What are the main findings and conclusions?' },
  { icon: FileText, title: 'Action items', prompt: 'List the key takeaways and action items' },
  { icon: BarChart3, title: 'Metrics & trends', prompt: 'Identify important numbers, metrics, and trends' },
  { icon: Layers, title: 'Topic breakdown', prompt: 'Give me a structured overview of all topics covered' },
];

export default function App() {
  const [showIntro, setShowIntro] = useState(true);
  const [view, setView] = useState<ViewTab>('chat');
  const [health, setHealth] = useState<HealthResponse>({ ollama_online: false, ollama_url: '', models: ['gemma3:1b'] });
  const [model, setModel] = useState('gemma3:1b');
  const [style, setStyle] = useState<ResponseStyle>('Balanced');

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [convSearch, setConvSearch] = useState('');
  const [activeId, setActiveId] = useState<string | null>(null);
  const [title, setTitle] = useState('New Chat');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedDocs, setSelectedDocs] = useState<string[]>([]);

  const [mentionOpen, setMentionOpen] = useState(false);
  const [mentionQuery, setMentionQuery] = useState('');
  const [mentionIndex, setMentionIndex] = useState(0);

  const [documents, setDocuments] = useState<DocStat[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);

  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<Record<string, 'up' | 'down'>>({});
  const [renaming, setRenaming] = useState(false);
  const [renameVal, setRenameVal] = useState('');

  const [previewDoc, setPreviewDoc] = useState<string | null>(null);
  const [previewItems, setPreviewItems] = useState<DocPreviewItem[]>([]);
  const [dragOver, setDragOver] = useState(false);

  const endRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const mentionBoxRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = useCallback(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(h);
      if (h.models.length && !h.models.includes(model)) {
        setModel(h.models[0]);
      }
    } catch {
      setHealth((prev) => ({ ...prev, ollama_online: false }));
    }
  }, [model]);

  const refreshConversations = useCallback(async (q = convSearch) => {
    try {
      const res = await api.listConversations(q);
      setConversations(res.conversations);
      return res.conversations;
    } catch {
      return [];
    }
  }, [convSearch]);

  const refreshDocuments = useCallback(async () => {
    try {
      const res = await api.listDocuments();
      setDocuments(res.documents);
    } catch {
      // ignore
    }
  }, []);

  const refreshAnalytics = useCallback(async () => {
    try {
      const res = await api.analytics();
      setAnalytics(res);
    } catch {
      // ignore
    }
  }, []);

  const loadConv = useCallback(async (id: string) => {
    const detail = await api.getConversation(id);
    setActiveId(detail.id);
    setTitle(detail.title);
    setMessages(detail.messages || []);
    if (detail.source_filters && detail.source_filters.length > 0) {
      setSelectedDocs(detail.source_filters);
    } else if (detail.source_filter) {
      setSelectedDocs([detail.source_filter]);
    } else {
      setSelectedDocs([]);
    }
  }, []);

  const createNewChat = useCallback(async () => {
    const created = await api.createConversation();
    setActiveId(created.id);
    setTitle(created.title);
    setMessages([]);
    setSelectedDocs([]);
    setMentionOpen(false);
    setView('chat');
    await refreshConversations();
  }, [refreshConversations]);

  // Initial boot
  useEffect(() => {
    (async () => {
      await Promise.all([refreshHealth(), refreshDocuments()]);
      const list = await refreshConversations('');
      if (list.length > 0) {
        await loadConv(list[0].id);
      } else {
        await createNewChat();
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const t = setTimeout(() => refreshConversations(convSearch), 180);
    return () => clearTimeout(t);
  }, [convSearch, refreshConversations]);

  useEffect(() => {
    if (view === 'analytics') refreshAnalytics();
    if (view === 'documents') refreshDocuments();
  }, [view, refreshAnalytics, refreshDocuments]);

  useEffect(() => {
    scrollToBottom();
  }, [messages, streaming, scrollToBottom]);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (
        mentionOpen &&
        mentionBoxRef.current &&
        !mentionBoxRef.current.contains(e.target as Node) &&
        composerRef.current &&
        !composerRef.current.contains(e.target as Node)
      ) {
        setMentionOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [mentionOpen]);

  const filteredMentionDocs = useMemo(() => {
    const q = mentionQuery.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter((d) => d.source.toLowerCase().includes(q));
  }, [documents, mentionQuery]);

  const toggleDoc = useCallback((source: string) => {
    setSelectedDocs((prev) =>
      prev.includes(source) ? prev.filter((s) => s !== source) : [...prev, source]
    );
  }, []);

  const stripTrailingMentionToken = (val: string) =>
    val.replace(/(?:^|\s)@[^\s@]*$/, (m) => (m.startsWith(' ') ? ' ' : ''));

  const handleInputChange = (val: string) => {
    setInput(val);
    const match = val.match(/(?:^|\s)@([^\s@]*)$/);
    if (match) {
      setMentionOpen(true);
      setMentionQuery(match[1]);
      setMentionIndex(0);
    } else {
      setMentionOpen(false);
      setMentionQuery('');
    }
  };

  const selectDocFromMention = (source: string) => {
    toggleDoc(source);
    setInput((prev) => stripTrailingMentionToken(prev));
    setMentionQuery('');
    composerRef.current?.focus();
  };

  const sendMessage = async (textOverride?: string, regenerate = false) => {
    const text = (textOverride ?? input).trim();
    if (streaming || (!text && !regenerate)) return;

    let cid = activeId;
    if (!cid) {
      const c = await api.createConversation();
      cid = c.id;
      setActiveId(cid);
    }

    const nowTs = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setInput('');
    setMentionOpen(false);
    setMentionQuery('');
    setView('chat');
    setStreaming(true);

    setMessages((prev) => {
      const base = regenerate && prev[prev.length - 1]?.role === 'assistant' ? prev.slice(0, -1) : prev;
      const withUser = regenerate ? base : [...base, { role: 'user' as const, content: text, timestamp: nowTs }];
      return [
        ...withUser,
        { role: 'assistant' as const, content: '', timestamp: nowTs, label: 'Thinking…', sources: [], model },
      ];
    });

    try {
      await api.streamChat(
        {
          conversation_id: cid,
          message: text,
          model,
          style,
          source_filter: selectedDocs.length === 1 ? selectedDocs[0] : null,
          source_filters: selectedDocs,
          regenerate,
        },
        {
          onMeta: (meta) => {
            setTitle(meta.title);
            if (meta.source_filters && meta.source_filters.length > 0) {
              setSelectedDocs(meta.source_filters);
            }
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last?.role === 'assistant') {
                next[next.length - 1] = { ...last, label: meta.label, sources: meta.sources };
              }
              return next;
            });
          },
          onToken: (tok) => {
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last?.role === 'assistant') {
                next[next.length - 1] = { ...last, content: last.content + tok };
              }
              return next;
            });
          },
          onDone: (done) => {
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last?.role === 'assistant') {
                next[next.length - 1] = { ...last, timestamp: done.timestamp, model: done.model };
              }
              return next;
            });
          },
        }
      );
    } catch (err) {
      setMessages((prev) => {
        const next = [...prev];
        const last = next[next.length - 1];
        if (last?.role === 'assistant') {
          next[next.length - 1] = {
            ...last,
            label: 'Error',
            content: `Failed to reach backend API: ${err instanceof Error ? err.message : String(err)}`,
          };
        }
        return next;
      });
    } finally {
      setStreaming(false);
      await refreshConversations();
    }
  };

  const handleUpload = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (!files.length) return;
    setUploading(true);
    setUploadNotice(null);
    try {
      const res = await api.uploadDocuments(files);
      const ok = res.results.filter((r) => r.status === 'ok').length;
      const exists = res.results.filter((r) => r.status === 'exists').length;
      setUploadNotice(`Processed ${files.length} file(s): ${ok} newly indexed, ${exists} already stored.`);
      await refreshDocuments();
    } catch (e) {
      setUploadNotice(`Upload failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setUploading(false);
    }
  };

  const openPreview = async (src: string) => {
    setPreviewDoc(src);
    setPreviewItems([]);
    const res = await api.previewDocument(src);
    setPreviewItems(res.items);
  };

  const handleRenameSubmit = async () => {
    if (!activeId || !renameVal.trim()) return;
    await api.renameConversation(activeId, renameVal.trim());
    setTitle(renameVal.trim());
    setRenaming(false);
    await refreshConversations();
  };

  const grouped = useMemo(() => groupByDate(conversations), [conversations]);

  if (showIntro) {
    return (
      <IntroPage
        onEnter={() => setShowIntro(false)}
        ollamaOnline={health.ollama_online}
        docCount={documents.length}
      />
    );
  }

  return (
    <div className="flex h-screen overflow-hidden text-slate-100">
      {/* ── Sidebar ── */}
      <aside className="hidden w-72 shrink-0 flex-col border-r border-slate-800/80 bg-[#0C0F16]/95 md:flex">
        <button
          type="button"
          onClick={() => setShowIntro(true)}
          className="flex items-center gap-3 px-4 pt-5 pb-4 text-left transition hover:opacity-90"
          title="Back to Intro Page"
        >
          <img
            src="/logo.svg"
            alt="SecondBrain"
            className="h-9 w-9 shrink-0 rounded-xl shadow-lg shadow-indigo-500/25"
          />
          <div>
            <div className="font-display text-base font-bold leading-none tracking-tight text-white">
              SecondBrain
            </div>
            <div className="mt-1 font-mono text-[10px] uppercase tracking-[0.14em] text-cyan-400">
              Obsidian Neural
            </div>
          </div>
        </button>

        <div className="px-3 pb-3">
          <button
            onClick={createNewChat}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-indigo-500 px-3 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:brightness-110"
          >
            <Plus className="h-4 w-4" /> New Conversation
          </button>
        </div>

        <div className="space-y-3 border-y border-slate-800/70 px-3 py-3">
          <div>
            <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Ollama Model
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full rounded-lg border border-slate-700/80 bg-[#131823] px-2.5 py-1.5 text-xs text-slate-200 outline-none focus:border-cyan-400"
            >
              {health.models.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Response Style
            </label>
            <div className="grid grid-cols-3 gap-1 rounded-lg border border-slate-800 bg-[#111520] p-0.5">
              {(['Precise', 'Balanced', 'Creative'] as ResponseStyle[]).map((s) => (
                <button
                  key={s}
                  onClick={() => setStyle(s)}
                  className={`rounded-md py-1 text-[11px] font-medium transition ${
                    style === s ? 'bg-cyan-500/20 text-cyan-300' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                Document Scope ({selectedDocs.length || 'All'})
              </label>
              {selectedDocs.length > 0 && (
                <button
                  onClick={() => setSelectedDocs([])}
                  className="font-mono text-[10px] text-cyan-400 hover:text-cyan-300"
                >
                  Clear
                </button>
              )}
            </div>
            {documents.length === 0 ? (
              <div className="rounded-lg border border-slate-800 bg-[#121621] px-2.5 py-2 text-[11px] text-slate-500">
                Upload docs in Documents tab
              </div>
            ) : (
              <div className="max-h-36 space-y-1 overflow-y-auto pr-0.5">
                {documents.map((d) => {
                  const checked = selectedDocs.includes(d.source);
                  return (
                    <button
                      key={d.source}
                      onClick={() => toggleDoc(d.source)}
                      className={`flex w-full items-center gap-2 rounded-lg border px-2 py-1.5 text-left text-[11px] transition ${
                        checked
                          ? 'border-cyan-500/40 bg-cyan-500/12 text-cyan-200'
                          : 'border-slate-800/80 bg-[#121621] text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      <span
                        className={`flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded border text-[9px] ${
                          checked ? 'border-cyan-400 bg-cyan-400 text-[#080A0F]' : 'border-slate-600'
                        }`}
                      >
                        {checked && <Check className="h-2.5 w-2.5 stroke-[3]" />}
                      </span>
                      <span className="min-w-0 flex-1 truncate">{d.source}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        <div className="px-3 pt-3 pb-2">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              value={convSearch}
              onChange={(e) => setConvSearch(e.target.value)}
              placeholder="Search conversations…"
              className="w-full rounded-lg border border-slate-800 bg-[#121621] py-1.5 pr-2.5 pl-8 text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-cyan-500/60"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-2 pb-4">
          {grouped.map(([group, items]) => (
            <div key={group} className="mb-3">
              <div className="px-2 py-1 font-mono text-[10px] uppercase tracking-widest text-slate-500">
                {group}
              </div>
              <div className="space-y-0.5">
                {items.map((c) => {
                  const active = c.id === activeId;
                  return (
                    <div
                      key={c.id}
                      className={`group flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs transition ${
                        active
                          ? 'bg-indigo-500/18 text-white ring-1 ring-indigo-500/35'
                          : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                      }`}
                    >
                      <button
                        onClick={() => { loadConv(c.id); setView('chat'); }}
                        className="min-w-0 flex-1 truncate text-left font-medium"
                      >
                        {c.title}
                      </button>
                      <button
                        onClick={async () => {
                          await api.pinConversation(c.id, !c.pinned);
                          await refreshConversations();
                        }}
                        className={`rounded p-1 opacity-0 transition group-hover:opacity-100 ${
                          c.pinned ? 'text-amber-400 opacity-100' : 'text-slate-500 hover:text-slate-200'
                        }`}
                        title={c.pinned ? 'Unpin' : 'Pin'}
                      >
                        <Pin className="h-3 w-3" />
                      </button>
                      <button
                        onClick={async () => {
                          await api.deleteConversation(c.id);
                          const rem = await refreshConversations();
                          if (c.id === activeId) {
                            if (rem.length) await loadConv(rem[0].id);
                            else await createNewChat();
                          }
                        }}
                        className="rounded p-1 text-slate-500 opacity-0 transition hover:text-rose-400 group-hover:opacity-100"
                        title="Delete"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </aside>

      {/* ── Main Content ── */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#0A0D14]/85 px-5 py-3 backdrop-blur-md">
          <div className="flex min-w-0 items-center gap-3">
            {renaming ? (
              <div className="flex items-center gap-1.5">
                <input
                  value={renameVal}
                  onChange={(e) => setRenameVal(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleRenameSubmit()}
                  className="rounded-lg border border-cyan-500/60 bg-[#141925] px-2.5 py-1 text-sm text-white outline-none"
                  autoFocus
                />
                <button onClick={handleRenameSubmit} className="rounded-md bg-cyan-500/20 p-1 text-cyan-300">
                  <Check className="h-4 w-4" />
                </button>
                <button onClick={() => setRenaming(false)} className="rounded-md p-1 text-slate-400">
                  <X className="h-4 w-4" />
                </button>
              </div>
            ) : (
              <div className="flex min-w-0 items-center gap-2">
                <h1 className="truncate font-display text-lg font-bold tracking-tight text-white">
                  {view === 'chat' ? title : view === 'documents' ? 'Document Library' : 'Workspace Analytics'}
                </h1>
                {view === 'chat' && activeId && (
                  <button
                    onClick={() => { setRenameVal(title); setRenaming(true); }}
                    className="rounded p-1 text-slate-500 transition hover:bg-slate-800 hover:text-slate-200"
                    title="Rename conversation"
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2.5">
            {/* Segmented Nav */}
            <nav className="flex items-center rounded-xl border border-slate-800 bg-[#121622] p-0.5">
              {([
                { id: 'chat', label: 'Chat', Icon: MessageSquare },
                { id: 'documents', label: 'Documents', Icon: FolderOpen },
                { id: 'analytics', label: 'Analytics', Icon: BarChart3 },
              ] as const).map(({ id, label, Icon }) => (
                <button
                  key={id}
                  onClick={() => setView(id)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    view === id
                      ? 'bg-gradient-to-r from-indigo-500/30 to-cyan-500/20 text-white ring-1 ring-indigo-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" /> {label}
                </button>
              ))}
            </nav>

            {view === 'chat' && messages.length > 0 && (
              <button
                onClick={() => downloadFile(`${title.replace(/\W+/g, '_')}.md`, exportChatMd(title, messages), 'text/markdown')}
                className="hidden items-center gap-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-500/20 sm:flex"
                title="Export chat as Markdown"
              >
                <Download className="h-3.5 w-3.5" /> MD
              </button>
            )}

            <button
              onClick={refreshHealth}
              className="flex items-center gap-2 rounded-full border border-slate-700/80 bg-[#121722] px-3 py-1 font-mono text-[11px] text-slate-300 transition hover:border-slate-500"
              title="Refresh Ollama status"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health.ollama_online ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-rose-500 shadow-[0_0_8px_#f43f5e]'
                }`}
              />
              <span className="hidden sm:inline">
                {health.ollama_online ? model : 'Offline'}
              </span>
            </button>
          </div>
        </header>

        {/* ── VIEW: CHAT ── */}
        {view === 'chat' && (
          <div className="flex min-h-0 flex-1 flex-col">
            <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
              <div className="mx-auto max-w-4xl">
                {selectedDocs.length > 0 && (
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-4 py-2 text-xs text-cyan-200">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="mr-1 font-mono text-[11px] text-cyan-300">
                        Active ({selectedDocs.length}):
                      </span>
                      {selectedDocs.map((docName) => (
                        <span
                          key={docName}
                          className="inline-flex items-center gap-1 rounded-md border border-cyan-400/30 bg-[#0D1622] px-2 py-0.5 font-mono text-[11px] text-cyan-200"
                        >
                          <FileText className="h-3 w-3" /> {docName}
                          <button
                            onClick={() => toggleDoc(docName)}
                            className="ml-0.5 text-cyan-400 hover:text-white"
                            title={`Remove ${docName}`}
                          >
                            <X className="h-3 w-3" />
                          </button>
                        </span>
                      ))}
                    </div>
                    <button
                      onClick={() => setSelectedDocs([])}
                      className="rounded-md px-2 py-0.5 font-semibold text-cyan-300 hover:bg-cyan-500/20"
                    >
                      Clear all
                    </button>
                  </div>
                )}

                {messages.length === 0 ? (
                  <div className="pt-8 pb-6">
                    <div className="rounded-3xl border border-slate-800/90 bg-gradient-to-b from-[#141A26]/80 to-[#0E121B]/60 p-8 text-center shadow-2xl">
                      <img
                        src="/logo.svg"
                        alt="SecondBrain"
                        className="mx-auto mb-5 h-16 w-16 rounded-2xl shadow-xl shadow-cyan-500/20"
                      />
                      <h2 className="font-display text-3xl font-bold tracking-tight text-white">
                        Offline Document Intelligence
                      </h2>
                      <p className="mx-auto mt-2.5 max-w-lg text-sm leading-relaxed text-slate-400">
                        Query PDFs, Word docs, text notes, CSVs, and Excel workbooks privately with
                        local Ollama models and cited vector retrieval.
                      </p>
                      <div className="mt-5 flex flex-wrap justify-center gap-2 font-mono text-[11px] text-slate-300">
                        <span className="rounded-full border border-slate-700/80 bg-[#182030] px-3 py-1">100% Local</span>
                        <span className="rounded-full border border-slate-700/80 bg-[#182030] px-3 py-1">PDF · DOCX · TXT · CSV · XLSX</span>
                        <span className="rounded-full border border-slate-700/80 bg-[#182030] px-3 py-1">@filename Targeting</span>
                        <span className="rounded-full border border-slate-700/80 bg-[#182030] px-3 py-1">SSE Streaming</span>
                      </div>
                    </div>

                    <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                      {SUGGESTIONS.map(({ icon: Icon, title: sTitle, prompt }) => (
                        <button
                          key={sTitle}
                          onClick={() => sendMessage(prompt)}
                          className="group rounded-2xl border border-slate-800/90 bg-[#111621]/90 p-4 text-left transition hover:border-cyan-500/45 hover:bg-[#151C2B]"
                        >
                          <Icon className="mb-2 h-4 w-4 text-cyan-400 transition group-hover:scale-110" />
                          <div className="text-sm font-semibold text-slate-100">{sTitle}</div>
                          <div className="mt-1 line-clamp-2 text-xs text-slate-400">{prompt}</div>
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-5">
                    {messages.map((m, idx) =>
                      m.role === 'user' ? (
                        <div
                          key={idx}
                          className="flex items-start justify-between gap-4 rounded-xl border border-slate-700/70 border-l-4 border-l-indigo-500 bg-[#161C28] px-4 py-3.5"
                        >
                          <div className="whitespace-pre-wrap text-[15px] font-medium leading-relaxed text-white">
                            {m.content}
                          </div>
                          <span className="shrink-0 font-mono text-[11px] text-slate-500">{m.timestamp}</span>
                        </div>
                      ) : (
                        <div key={idx} className="rounded-2xl border border-slate-800/90 bg-[#10151F] p-5 shadow-lg">
                          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
                            <div className="flex items-center gap-2">
                              <span className="text-cyan-400">✦</span>
                              <span className="font-display text-xs font-semibold text-white">SecondBrain</span>
                              <span className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide ${badgeStyle(m.label)}`}>
                                {m.label || 'Answer'}
                              </span>
                            </div>
                            <span className="font-mono text-[10px] text-slate-500">
                              {m.model || model} · {m.timestamp}
                            </span>
                          </div>

                          <div className="sb-markdown text-[14.5px]">
                            {m.content ? (
                              <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                            ) : (
                              <div className="flex items-center gap-2 font-mono text-xs text-cyan-400">
                                <span className="h-2 w-2 animate-pulse rounded-full bg-cyan-400" />
                                Analyzing documents & generating answer…
                              </div>
                            )}
                          </div>

                          {m.sources && m.sources.length > 0 && (
                            <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-800/80 pt-3">
                              {Array.from(
                                new Map(m.sources.map((s) => [`${s.source}:${s.page}`, s])).values()
                              ).map((s) => (
                                <button
                                  key={`${s.source}:${s.page}`}
                                  onClick={() => toggleDoc(s.source)}
                                  className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/25 bg-cyan-500/10 px-2.5 py-1 font-mono text-[11px] text-cyan-300 transition hover:bg-cyan-500/20"
                                  title="Toggle this document in active scope"
                                >
                                  <FileText className="h-3 w-3" /> {s.source} · p.{s.page + 1}
                                </button>
                              ))}
                            </div>
                          )}

                          <div className="mt-3 flex items-center gap-1">
                            <button
                              onClick={() => setFeedback((f) => ({ ...f, [idx]: 'up' }))}
                              className={`rounded-lg p-1.5 transition ${
                                feedback[idx] === 'up' ? 'bg-emerald-500/20 text-emerald-300' : 'text-slate-500 hover:bg-slate-800 hover:text-slate-200'
                              }`}
                              title="Helpful"
                            >
                              <ThumbsUp className="h-3.5 w-3.5" />
                            </button>
                            <button
                              onClick={() => setFeedback((f) => ({ ...f, [idx]: 'down' }))}
                              className={`rounded-lg p-1.5 transition ${
                                feedback[idx] === 'down' ? 'bg-rose-500/20 text-rose-300' : 'text-slate-500 hover:bg-slate-800 hover:text-slate-200'
                              }`}
                              title="Not helpful"
                            >
                              <ThumbsDown className="h-3.5 w-3.5" />
                            </button>
                            <button
                              onClick={async () => {
                                await navigator.clipboard.writeText(m.content);
                                setCopiedIdx(idx);
                                setTimeout(() => setCopiedIdx(null), 1500);
                              }}
                              className="flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
                            >
                              {copiedIdx === idx ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                              {copiedIdx === idx ? 'Copied' : 'Copy'}
                            </button>
                            {idx === messages.length - 1 && !streaming && (
                              <button
                                onClick={() => sendMessage('', true)}
                                className="flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] text-slate-400 transition hover:bg-slate-800 hover:text-cyan-300"
                              >
                                <RefreshCw className="h-3.5 w-3.5" /> Regenerate
                              </button>
                            )}
                          </div>
                        </div>
                      )
                    )}
                    <div ref={endRef} />
                  </div>
                )}
              </div>
            </div>

            {/* Composer + @ Mention Popup */}
            <div className="border-t border-slate-800/70 bg-[#0A0D14]/90 px-4 py-3.5 backdrop-blur-md sm:px-8">
              <div className="relative mx-auto max-w-4xl">
                {mentionOpen && (
                  <div
                    ref={mentionBoxRef}
                    className="absolute right-0 bottom-full left-0 z-50 mb-2 overflow-hidden rounded-2xl border border-cyan-500/35 bg-[#0F1420]/98 shadow-2xl shadow-black/70 backdrop-blur-xl"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
                          @ Select Documents
                        </span>
                        <span className="rounded-full bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
                          {selectedDocs.length} selected
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        {documents.length > 0 && (
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedDocs(documents.map((d) => d.source));
                              setInput((prev) => stripTrailingMentionToken(prev));
                            }}
                            className="rounded-md border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
                          >
                            Select all
                          </button>
                        )}
                        {selectedDocs.length > 0 && (
                          <button
                            type="button"
                            onClick={() => setSelectedDocs([])}
                            className="rounded-md border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300 hover:border-rose-500/50 hover:text-rose-200"
                          >
                            Clear
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            setInput((prev) => stripTrailingMentionToken(prev));
                            setMentionOpen(false);
                            composerRef.current?.focus();
                          }}
                          className="rounded-md bg-cyan-500/20 px-2 py-0.5 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/30"
                        >
                          Done
                        </button>
                      </div>
                    </div>

                    <div className="max-h-60 overflow-y-auto p-1.5">
                      {filteredMentionDocs.length === 0 ? (
                        <div className="px-3 py-4 text-center text-xs text-slate-400">
                          {documents.length === 0
                            ? 'No documents indexed yet. Upload files in the Documents tab first.'
                            : `No documents match "${mentionQuery}"`}
                        </div>
                      ) : (
                        filteredMentionDocs.map((doc, idx) => {
                          const isSelected = selectedDocs.includes(doc.source);
                          const isHighlighted = idx === mentionIndex;
                          return (
                            <button
                              key={doc.source}
                              type="button"
                              onMouseEnter={() => setMentionIndex(idx)}
                              onClick={() => selectDocFromMention(doc.source)}
                              className={`flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left transition ${
                                isHighlighted
                                  ? 'bg-indigo-500/20 ring-1 ring-indigo-500/40'
                                  : isSelected
                                  ? 'bg-cyan-500/10'
                                  : 'hover:bg-slate-800/70'
                              }`}
                            >
                              <span
                                className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                                  isSelected
                                    ? 'border-cyan-400 bg-cyan-400 text-[#080A0F]'
                                    : 'border-slate-600 bg-slate-900'
                                }`}
                              >
                                {isSelected && <Check className="h-3 w-3 stroke-[3]" />}
                              </span>
                              <span className="shrink-0 rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-indigo-300">
                                {doc.ext}
                              </span>
                              <span className="min-w-0 flex-1 truncate text-sm font-medium text-slate-100">
                                {doc.source}
                              </span>
                              <span className="shrink-0 font-mono text-[10px] text-slate-400">
                                {doc.text}c · {doc.tables}t
                              </span>
                            </button>
                          );
                        })
                      )}
                    </div>
                  </div>
                )}

                {selectedDocs.length > 0 && (
                  <div className="mb-2 flex flex-wrap items-center gap-1.5 px-1">
                    {selectedDocs.map((docName) => (
                      <span
                        key={docName}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/12 px-2.5 py-1 font-mono text-[11px] text-cyan-200"
                      >
                        <FileText className="h-3 w-3" /> {docName}
                        <button
                          type="button"
                          onClick={() => toggleDoc(docName)}
                          className="text-cyan-400 hover:text-white"
                          title={`Remove ${docName}`}
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </span>
                    ))}
                    <button
                      type="button"
                      onClick={() => { setMentionOpen(true); setMentionQuery(''); setMentionIndex(0); }}
                      className="rounded-lg border border-dashed border-slate-700 px-2 py-1 font-mono text-[10px] text-slate-400 hover:border-cyan-500/50 hover:text-cyan-300"
                    >
                      + @ Add doc
                    </button>
                  </div>
                )}

                <form
                  onSubmit={(e) => { e.preventDefault(); sendMessage(); }}
                  className="flex items-end gap-2 rounded-2xl border border-slate-700/80 bg-[#121722] p-2 shadow-xl transition focus-within:border-cyan-400/70 focus-within:ring-2 focus-within:ring-cyan-500/15"
                >
                  <button
                    type="button"
                    onClick={() => {
                      setMentionOpen((o) => !o);
                      setMentionQuery('');
                      setMentionIndex(0);
                      composerRef.current?.focus();
                    }}
                    className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border font-mono text-sm font-bold transition ${
                      mentionOpen || selectedDocs.length > 0
                        ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
                        : 'border-slate-700/80 bg-[#182030] text-slate-300 hover:border-cyan-500/40 hover:text-cyan-300'
                    }`}
                    title="Attach one or more documents (@)"
                  >
                    @
                  </button>
                  <textarea
                    ref={composerRef}
                    rows={1}
                    value={input}
                    onChange={(e) => handleInputChange(e.target.value)}
                    onKeyDown={(e) => {
                      if (mentionOpen && filteredMentionDocs.length > 0) {
                        if (e.key === 'ArrowDown') {
                          e.preventDefault();
                          setMentionIndex((i) => (i + 1) % filteredMentionDocs.length);
                          return;
                        }
                        if (e.key === 'ArrowUp') {
                          e.preventDefault();
                          setMentionIndex((i) => (i - 1 + filteredMentionDocs.length) % filteredMentionDocs.length);
                          return;
                        }
                        if (e.key === 'Enter' || e.key === 'Tab') {
                          e.preventDefault();
                          selectDocFromMention(filteredMentionDocs[mentionIndex].source);
                          return;
                        }
                        if (e.key === 'Escape') {
                          e.preventDefault();
                          setMentionOpen(false);
                          return;
                        }
                      } else if (mentionOpen && e.key === 'Escape') {
                        e.preventDefault();
                        setMentionOpen(false);
                        return;
                      }
                      if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault();
                        sendMessage();
                      }
                    }}
                    placeholder="Type @ to pick documents (multi-select supported), then ask anything…"
                    className="max-h-36 flex-1 resize-none bg-transparent px-2 py-2 text-sm text-white placeholder-slate-500 outline-none"
                  />
                  <button
                    type="submit"
                    disabled={streaming || !input.trim()}
                    className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-400 text-[#080A0F] transition hover:brightness-110 disabled:opacity-40"
                  >
                    <Send className="h-4 w-4" />
                  </button>
                </form>
              </div>
            </div>
          </div>
        )}

        {/* ── VIEW: DOCUMENTS ── */}
        {view === 'documents' && (
          <div className="flex-1 overflow-y-auto px-5 py-6 sm:px-8">
            <div className="mx-auto max-w-5xl space-y-6">
              <div
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  if (e.dataTransfer.files.length) handleUpload(e.dataTransfer.files);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`cursor-pointer rounded-2xl border-2 border-dashed p-10 text-center transition ${
                  dragOver
                    ? 'border-cyan-400 bg-cyan-500/10'
                    : 'border-slate-700/80 bg-[#101520] hover:border-cyan-500/50'
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".pdf,.txt,.docx,.csv,.xlsx"
                  className="hidden"
                  onChange={(e) => e.target.files && handleUpload(e.target.files)}
                />
                <Upload className="mx-auto mb-3 h-8 w-8 text-cyan-400" />
                <div className="font-display text-lg font-semibold text-white">
                  {uploading ? 'Indexing documents…' : 'Drop files here or click to upload'}
                </div>
                <p className="mt-1 font-mono text-xs text-slate-400">
                  PDF · TXT · DOCX · CSV · XLSX — stored locally in ChromaDB
                </p>
              </div>

              {uploadNotice && (
                <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 text-sm text-cyan-200">
                  {uploadNotice}
                </div>
              )}

              <div>
                <h2 className="mb-3 font-display text-base font-semibold text-white">
                  Indexed Library ({documents.length})
                </h2>
                {documents.length === 0 ? (
                  <div className="rounded-2xl border border-slate-800 bg-[#10151F] p-8 text-center text-sm text-slate-400">
                    No documents indexed yet. Upload one above to begin.
                  </div>
                ) : (
                  <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    {documents.map((doc) => (
                      <div key={doc.source} className="flex flex-col justify-between rounded-2xl border border-slate-800/90 bg-[#111622] p-4 shadow-md">
                        <div>
                          <div className="mb-2 flex items-center justify-between">
                            <span className="inline-flex items-center gap-1 rounded-md border border-indigo-500/30 bg-indigo-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-indigo-300">
                              {doc.ext === 'CSV' || doc.ext === 'XLSX' ? <FileSpreadsheet className="h-3 w-3" /> : <FileText className="h-3 w-3" />}
                              {doc.ext}
                            </span>
                            <button
                              onClick={async () => {
                                await api.deleteDocument(doc.source);
                                setSelectedDocs((prev) => prev.filter((s) => s !== doc.source));
                                await refreshDocuments();
                              }}
                              className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-rose-400"
                              title="Remove from index"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                          <div className="break-words text-sm font-semibold text-white">{doc.source}</div>
                          <div className="mt-1 font-mono text-[11px] text-slate-400">
                            {doc.text} chunks · {doc.tables} tables
                          </div>
                        </div>

                        <div className="mt-4 flex gap-1.5">
                          <button
                            onClick={() => {
                              setSelectedDocs((prev) => (prev.includes(doc.source) ? prev : [...prev, doc.source]));
                              setView('chat');
                            }}
                            className="flex-1 rounded-lg bg-indigo-500/20 py-1.5 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/30"
                          >
                            {selectedDocs.includes(doc.source) ? 'Selected' : 'Chat'}
                          </button>
                          <button
                            onClick={() => {
                              setSelectedDocs([doc.source]);
                              sendMessage(`Summarize ${doc.source}`);
                            }}
                            className="flex-1 rounded-lg bg-cyan-500/15 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
                          >
                            Summary
                          </button>
                          <button
                            onClick={() => openPreview(doc.source)}
                            className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-500"
                          >
                            Inspect
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {previewDoc && (
                <div className="rounded-2xl border border-slate-700/80 bg-[#0E131D] p-5">
                  <div className="mb-4 flex items-center justify-between">
                    <div>
                      <div className="font-display text-base font-semibold text-white">Chunk & Table Inspector</div>
                      <div className="font-mono text-xs text-cyan-400">{previewDoc}</div>
                    </div>
                    <button
                      onClick={() => setPreviewDoc(null)}
                      className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:text-white"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                  <div className="max-h-96 space-y-3 overflow-y-auto pr-1">
                    {previewItems.map((item, i) => (
                      <div key={i} className="rounded-xl border border-slate-800 bg-[#141A26] p-3">
                        <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                          {item.type === 'table' ? '📊 Table' : '📝 Text'} · Page/Sheet {item.page}
                        </div>
                        <pre className="whitespace-pre-wrap break-words font-mono text-xs text-slate-200">
                          {item.content.slice(0, 1200)}
                        </pre>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ── VIEW: ANALYTICS ── */}
        {view === 'analytics' && (
          <div className="flex-1 overflow-y-auto px-5 py-6 sm:px-8">
            <div className="mx-auto max-w-5xl space-y-6">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {[
                  { label: 'Documents', value: analytics?.total_documents ?? documents.length },
                  { label: 'Text Chunks', value: analytics?.total_chunks ?? 0 },
                  { label: 'Extracted Tables', value: analytics?.total_tables ?? 0 },
                  { label: 'User Queries', value: analytics?.total_queries ?? 0 },
                ].map((k) => (
                  <div key={k.label} className="rounded-2xl border border-slate-800 bg-[#111622] p-5">
                    <div className="font-display text-3xl font-bold text-white">{k.value}</div>
                    <div className="mt-1 font-mono text-[11px] uppercase tracking-widest text-slate-400">{k.label}</div>
                  </div>
                ))}
              </div>

              <div className="grid gap-4 lg:grid-cols-3">
                <div className="rounded-2xl border border-slate-800 bg-[#111622] p-5 lg:col-span-2">
                  <h3 className="mb-4 font-display text-base font-semibold text-white">Chunks per Document</h3>
                  <div className="space-y-3">
                    {(analytics?.documents ?? []).map((d) => {
                      const max = Math.max(...(analytics?.documents ?? [{ total: 1 }]).map((x) => x.total), 1);
                      const pct = Math.round((d.total / max) * 100);
                      return (
                        <div key={d.source}>
                          <div className="mb-1 flex justify-between text-xs">
                            <span className="truncate text-slate-200">{d.source}</span>
                            <span className="ml-2 shrink-0 font-mono text-slate-400">{d.text}c · {d.tables}t</span>
                          </div>
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400"
                              style={{ width: `${Math.max(pct, 4)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                    {!analytics?.documents?.length && (
                      <div className="text-sm text-slate-500">Upload documents to view distribution.</div>
                    )}
                  </div>
                </div>

                <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-[#111622] p-5">
                  <div>
                    <h3 className="mb-3 font-display text-base font-semibold text-white">Engine Status</h3>
                    <div className="mb-3 flex items-center gap-2 text-sm">
                      <span className={`h-2.5 w-2.5 rounded-full ${health.ollama_online ? 'bg-emerald-400' : 'bg-rose-500'}`} />
                      <span className={health.ollama_online ? 'text-emerald-300' : 'text-rose-300'}>
                        {health.ollama_online ? 'Ollama Connected' : 'Ollama Offline'}
                      </span>
                    </div>
                    <div className="mb-4 font-mono text-xs text-slate-400">
                      Models: {health.models.join(', ')}
                    </div>
                  </div>
                  <button
                    onClick={async () => {
                      const data = await api.exportAll();
                      downloadFile('secondbrain_conversations.json', JSON.stringify(data, null, 2), 'application/json');
                    }}
                    className="flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-500/30 bg-cyan-500/10 py-2.5 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-500/20"
                  >
                    <Download className="h-3.5 w-3.5" /> Export All Conversations (JSON)
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
