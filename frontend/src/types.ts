export type ViewTab = 'chat' | 'documents' | 'analytics';
export type ResponseStyle = 'Precise' | 'Balanced' | 'Creative';

export interface SourceCitation {
  source: string;
  page: number;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp?: string;
  label?: string;
  sources?: SourceCitation[];
  model?: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created: string;
  pinned: boolean;
  source_filter: string | null;
  source_filters?: string[];
  msg_count: number;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created: string;
  pinned: boolean;
  source_filter: string | null;
  source_filters?: string[];
  messages: ChatMessage[];
}

export interface HealthResponse {
  ollama_online: boolean;
  ollama_url: string;
  models: string[];
}

export interface DocStat {
  source: string;
  ext: string;
  text: number;
  tables: number;
  total: number;
}

export interface DocPreviewItem {
  type: 'text' | 'table';
  page: number;
  content: string;
}

export interface AnalyticsResponse {
  total_documents: number;
  total_chunks: number;
  total_tables: number;
  total_conversations: number;
  total_queries: number;
  documents: DocStat[];
  by_extension: { ext: string; count: number }[];
}
