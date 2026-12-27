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

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    throw new Error(`${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthResponse>('/api/health'),

  listConversations: (q = '') =>
    jsonFetch<{ conversations: ConversationSummary[] }>(
      `/api/conversations?q=${encodeURIComponent(q)}`
    ),

  createConversation: () =>
    jsonFetch<ConversationDetail>('/api/conversations', { method: 'POST' }),

  getConversation: (id: string) =>
    jsonFetch<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}`),

  renameConversation: (id: string, title: string) =>
    jsonFetch<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}/rename`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    }),

  pinConversation: (id: string, pinned: boolean) =>
    jsonFetch<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}/pin`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pinned }),
    }),

  deleteConversation: (id: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  listDocuments: () => jsonFetch<{ documents: DocStat[] }>('/api/documents'),

  uploadDocuments: async (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    return jsonFetch<{ results: { source: string; status: string; text?: number; tables?: number; error?: string }[] }>(
      '/api/documents/upload',
      { method: 'POST', body: fd }
    );
  },

  previewDocument: (source: string) =>
    jsonFetch<{ source: string; items: DocPreviewItem[]; total: number }>(
      `/api/documents/${encodeURIComponent(source)}/preview`
    ),

  deleteDocument: (source: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/documents/${encodeURIComponent(source)}`, {
      method: 'DELETE',
    }),

  analytics: () => jsonFetch<AnalyticsResponse>('/api/analytics'),

  exportAll: () => jsonFetch<{ conversations: ConversationDetail[] }>('/api/export/all'),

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
