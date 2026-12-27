import type {
  AnalyticsResponse,
  ConversationDetail,
  ConversationSummary,
  DocPreviewItem,
  DocStat,
  HealthResponse,
  ResponseStyle,
  SourceCitation,
} from './types';

// Automatic Demo Mode: activates when deployed as a static site (e.g. Vercel / Netlify)
// where the local FastAPI + Ollama backend isn't reachable.
let demoMode = false;

const DEMO_DOCS: DocStat[] = [
  { source: 'Offline_AI_Research_Paper.pdf', ext: 'PDF', text: 18, tables: 2, total: 20 },
  { source: 'Q3_Sales_Report.xlsx', ext: 'XLSX', text: 4, tables: 3, total: 7 },
  { source: 'Project_Proposal.docx', ext: 'DOCX', text: 11, tables: 1, total: 12 },
  { source: 'Student_Marks_Sample.pdf', ext: 'PDF', text: 3, tables: 2, total: 5 },
];

const DEMO_PREVIEWS: Record<string, DocPreviewItem[]> = {
  'Offline_AI_Research_Paper.pdf': [
    {
      type: 'text',
      page: 1,
      content:
        'Abstract: SecondBrain demonstrates how quantized local LLMs combined with all-MiniLM-L6-v2 embeddings and ChromaDB enable fully offline, privacy-preserving document intelligence.',
    },
    {
      type: 'table',
      page: 3,
      content: 'Metric,Local RAG (Ollama),Cloud Baseline\nLatency (TTFT),0.42s,0.68s\nPrivacy,100% Local,External API\nCost / month,$0,$20+',
    },
  ],
  'Q3_Sales_Report.xlsx': [
    {
      type: 'table',
      page: 1,
      content: 'Region,Revenue_USD,Growth_Pct\nSouth India,428000,+18.4%\nNorth India,361500,+12.1%\nAPAC,512000,+21.7%',
    },
  ],
};

const demoConversations: Record<string, ConversationDetail> = {
  'demo-welcome': {
    id: 'demo-welcome',
    title: 'Welcome Demo Tour',
    created: new Date().toISOString(),
    pinned: true,
    source_filter: null,
    source_filters: [],
    messages: [
      {
        role: 'user',
        content: 'What can SecondBrain do offline?',
        timestamp: '09:30',
      },
      {
        role: 'assistant',
        label: 'Demo Preview',
        model: 'demo-mode',
        timestamp: '09:30',
        sources: [{ source: 'Offline_AI_Research_Paper.pdf', page: 0 }],
        content:
          'You are viewing the **live interactive Demo Mode** of **SecondBrain** (hosted without a local Ollama backend).\n\n- **Multi-Doc `@` Targeting**: Type `@` below to pick **one or multiple documents** and ask questions across them.\n- **Document Library**: Open the **Documents** tab to browse and inspect sample chunks & tables.\n- **Analytics**: View workspace KPIs and distribution charts.\n\n*To run with real private AI answers, clone the repo and double-click `start.bat` on Windows!*',
      },
    ],
  },
};

function buildDemoReply(message: string, filters: string[]): { label: string; content: string; sources: SourceCitation[] } {
  const docs = filters.length > 0 ? filters : [DEMO_DOCS[0].source];
  const low = message.toLowerCase();
  const cites = docs.map((d) => ({ source: d, page: 0 }));

  if (low.includes('table') || low.includes('sales') || low.includes('revenue') || low.includes('metric')) {
    return {
      label: 'Table Analysis (Demo)',
      sources: [{ source: 'Q3_Sales_Report.xlsx', page: 0 }],
      content:
        'Here is a **sample table analysis** from `Q3_Sales_Report.xlsx`:\n\n| Region | Revenue (USD) | Growth |\n|---|---|---|\n| APAC | $512,000 | +21.7% |\n| South India | $428,000 | +18.4% |\n| North India | $361,500 | +12.1% |\n\n*Note: This is simulated Demo Mode data. Connect the local FastAPI + Ollama backend via `start.bat` for real document analysis.*',
    };
  }

  if (docs.length > 1) {
    return {
      label: 'Multi-Doc Analysis (Demo)',
      sources: cites,
      content:
        `Analyzing **${docs.length} selected documents** together:\n\n` +
        docs.map((d) => `- **${d}** — indexed and included in the cross-document context`).join('\n') +
        `\n\n**Key Synthesis (Demo):** All selected sources emphasize privacy-first offline RAG workflows, structured table parsing, and low-latency local inference.\n\n*Clone the repo and run \`start.bat\` to run this multi-doc query against your actual files with Ollama!*`,
    };
  }

  return {
    label: 'Summary (Demo)',
    sources: cites,
    content:
      `Here is a **demo preview answer** grounded in **${docs[0]}**:\n\n- **Privacy-first**: Documents stay in local ChromaDB (` +
      '`second_brain_db`' +
      `).\n- **Multi-format**: Supports **PDF, TXT, DOCX, CSV, and XLSX**.\n- **Streaming UX**: Responses stream token-by-token via SSE.\n\n*Tip: Try typing \`@\` in the chat box to select multiple documents!*`,
  };
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    throw new Error(`${res.status} ${res.statusText}`);
  }
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('application/json')) {
    throw new Error('Non-JSON response (static host)');
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: async (): Promise<HealthResponse> => {
    try {
      const h = await jsonFetch<HealthResponse>('/api/health');
      demoMode = false;
      return h;
    } catch {
      demoMode = true;
      return { ollama_online: false, ollama_url: 'demo-mode', models: ['demo-preview'] };
    }
  },

  listConversations: async (q = '') => {
    if (demoMode) {
      const needle = q.trim().toLowerCase();
      const list: ConversationSummary[] = Object.values(demoConversations)
        .filter((c) => !needle || c.title.toLowerCase().includes(needle))
        .map((c) => ({
          id: c.id,
          title: c.title,
          created: c.created,
          pinned: c.pinned,
          source_filter: c.source_filter,
          source_filters: c.source_filters,
          msg_count: c.messages.filter((m) => m.role === 'user').length,
        }));
      return { conversations: list };
    }
    try {
      return await jsonFetch<{ conversations: ConversationSummary[] }>(
        `/api/conversations?q=${encodeURIComponent(q)}`
      );
    } catch {
      demoMode = true;
      return { conversations: [] };
    }
  },

  createConversation: async (): Promise<ConversationDetail> => {
    if (demoMode) {
      const id = `demo-${Date.now().toString(36)}`;
      const c: ConversationDetail = {
        id,
        title: 'New Chat',
        created: new Date().toISOString(),
        pinned: false,
        source_filter: null,
        source_filters: [],
        messages: [],
      };
      demoConversations[id] = c;
      return c;
    }
    return jsonFetch<ConversationDetail>('/api/conversations', { method: 'POST' });
  },

  getConversation: async (id: string): Promise<ConversationDetail> => {
    if (demoMode) {
      return demoConversations[id] ?? Object.values(demoConversations)[0];
    }
    return jsonFetch<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}`);
  },

  renameConversation: async (id: string, title: string): Promise<ConversationDetail> => {
    if (demoMode) {
      const c = demoConversations[id];
      if (c) c.title = title;
      return c;
    }
    return jsonFetch<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}/rename`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    });
  },

  pinConversation: async (id: string, pinned: boolean): Promise<ConversationDetail> => {
    if (demoMode) {
      const c = demoConversations[id];
      if (c) c.pinned = pinned;
      return c;
    }
    return jsonFetch<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}/pin`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pinned }),
    });
  },

  deleteConversation: async (id: string) => {
    if (demoMode) {
      delete demoConversations[id];
      return { deleted: true };
    }
    return jsonFetch<{ deleted: boolean }>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  listDocuments: async () => {
    if (demoMode) return { documents: DEMO_DOCS };
    try {
      return await jsonFetch<{ documents: DocStat[] }>('/api/documents');
    } catch {
      demoMode = true;
      return { documents: DEMO_DOCS };
    }
  },

  uploadDocuments: async (files: File[]) => {
    if (demoMode) {
      return {
        results: files.map((f) => ({
          source: f.name,
          status: 'exists',
          text: 1,
          tables: 0,
        })),
      };
    }
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    return jsonFetch<{
      results: { source: string; status: string; text?: number; tables?: number; error?: string }[];
    }>('/api/documents/upload', { method: 'POST', body: fd });
  },

  previewDocument: async (source: string) => {
    if (demoMode) {
      const items = DEMO_PREVIEWS[source] ?? [
        { type: 'text' as const, page: 1, content: `Sample extracted preview for ${source}. Run locally via start.bat to inspect your real uploaded files.` },
      ];
      return { source, items, total: items.length };
    }
    return jsonFetch<{ source: string; items: DocPreviewItem[]; total: number }>(
      `/api/documents/${encodeURIComponent(source)}/preview`
    );
  },

  deleteDocument: async (source: string) => {
    if (demoMode) return { deleted: true };
    return jsonFetch<{ deleted: boolean }>(`/api/documents/${encodeURIComponent(source)}`, {
      method: 'DELETE',
    });
  },

  analytics: async (): Promise<AnalyticsResponse> => {
    if (demoMode) {
      const byExt: Record<string, number> = {};
      DEMO_DOCS.forEach((d) => { byExt[d.ext] = (byExt[d.ext] || 0) + 1; });
      return {
        total_documents: DEMO_DOCS.length,
        total_chunks: DEMO_DOCS.reduce((s, d) => s + d.text, 0),
        total_tables: DEMO_DOCS.reduce((s, d) => s + d.tables, 0),
        total_conversations: Object.keys(demoConversations).length,
        total_queries: Object.values(demoConversations).reduce(
          (s, c) => s + c.messages.filter((m) => m.role === 'user').length,
          0
        ),
        documents: DEMO_DOCS,
        by_extension: Object.entries(byExt).map(([ext, count]) => ({ ext, count })),
      };
    }
    return jsonFetch<AnalyticsResponse>('/api/analytics');
  },

  exportAll: async () => {
    if (demoMode) return { conversations: Object.values(demoConversations) };
    return jsonFetch<{ conversations: ConversationDetail[] }>('/api/export/all');
  },

  streamChat: async (
    payload: {
      conversation_id: string;
      message: string;
      model: string;
      style: ResponseStyle;
      source_filter?: string | null;
      source_filters?: string[];
      regenerate?: boolean;
    },
    handlers: {
      onMeta?: (meta: {
        label: string;
        sources: SourceCitation[];
        title: string;
        source_filter: string | null;
        source_filters?: string[];
      }) => void;
      onToken?: (token: string) => void;
      onDone?: (done: { timestamp: string; model: string }) => void;
    }
  ) => {
    if (demoMode) {
      const conv = demoConversations[payload.conversation_id];
      const filters = payload.source_filters ?? (payload.source_filter ? [payload.source_filter] : []);
      const reply = buildDemoReply(payload.message, filters);
      const newTitle =
        conv && conv.title === 'New Chat'
          ? payload.message.split(/\s+/).slice(0, 6).join(' ')
          : conv?.title ?? 'Demo Chat';
      if (conv) {
        conv.title = newTitle;
        if (!payload.regenerate) {
          conv.messages.push({
            role: 'user',
            content: payload.message,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          });
        } else if (conv.messages[conv.messages.length - 1]?.role === 'assistant') {
          conv.messages.pop();
        }
      }
      handlers.onMeta?.({
        label: reply.label,
        sources: reply.sources,
        title: newTitle,
        source_filter: filters.length === 1 ? filters[0] : null,
        source_filters: filters,
      });
      const words = reply.content.split(' ');
      for (let i = 0; i < words.length; i++) {
        handlers.onToken?.((i === 0 ? '' : ' ') + words[i]);
        await new Promise((r) => setTimeout(r, 18));
      }
      const ts = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      conv?.messages.push({
        role: 'assistant',
        content: reply.content,
        label: reply.label,
        sources: reply.sources,
        timestamp: ts,
        model: 'demo-mode',
      });
      handlers.onDone?.({ timestamp: ts, model: 'demo-mode' });
      return;
    }

    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok || !res.body) {
      throw new Error(`Stream error: ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() ?? '';

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data:')) continue;
        const raw = line.slice(5).trim();
        if (!raw) continue;
        try {
          const evt = JSON.parse(raw);
          if (evt.type === 'meta') handlers.onMeta?.(evt);
          else if (evt.type === 'token') handlers.onToken?.(evt.content);
          else if (evt.type === 'done') handlers.onDone?.(evt);
        } catch {
          // ignore malformed chunk
        }
      }
    }
  },
};
