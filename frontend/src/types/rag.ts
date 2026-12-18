/**
 * RAG domain models matching backend/app/rag/models.py.
 */

export interface QueryResult {
  chunk_id: string;
  repo_id: string;
  file_path: string;
  language: string;
  chunk_type: string;
  symbol_name: string | null;
  start_line: number | null;
  end_line: number | null;
  content: string;
  distance: number;
  score: number;
  metadata: Record<string, unknown>;
}

export interface SearchRequest {
  repo_url?: string | null;
  repo_id?: string | null;
  query: string;
  top_k?: number;
  language?: string | null;
}

export interface SearchResponse {
  repo_id: string;
  query: string;
  total_results: number;
  results: QueryResult[];
  duration_ms: number | null;
}

export interface IndexRequest {
  repo_url: string;
  force_reindex?: boolean;
}

export interface IndexResponse {
  repo_id: string;
  status: "success" | "already_indexed" | "failed" | string;
  chunks_indexed: number;
  chunks_skipped: number;
  stale_chunks_purged: number;
  duration_ms: number | null;
}

export interface RepositoryStatusResponse {
  repo_id: string;
  is_indexed: boolean;
  total_chunks: number;
  languages: string[];
}

export interface DeleteResponse {
  repo_id: string;
  chunks_deleted: number;
  status: string;
}

