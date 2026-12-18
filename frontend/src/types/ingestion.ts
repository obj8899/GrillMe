/**
 * Ingestion domain models matching backend/app/ingestion/models.py.
 */

export interface RepoMetadata {
  owner: string;
  name: string;
  full_name: string;
  url: string;
  default_branch: string;
  description: string | null;
  stars: number;
  commit_sha: string | null;
}

export interface CodeChunk {
  repo_owner: string;
  repo_name: string;
  repo_url: string;
  branch_or_commit: string | null;
  file_path: string;
  language: string;
  content: string;
  chunk_index: number;
  start_line: number | null;
  end_line: number | null;
  symbol_name: string | null;
  chunk_type: string;
}

export interface IngestionRequest {
  repo_url: string;
}

export interface IngestionResponse {
  status: "success" | "partial_success" | "failed" | string;
  repository: RepoMetadata;
  files_discovered: int_number;
  files_selected: int_number;
  files_skipped: int_number;
  chunks_produced: int_number;
  warnings: string[];
  duration_ms: number | null;
}

type int_number = number;

