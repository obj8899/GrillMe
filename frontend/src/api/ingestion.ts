import { apiClient } from "./client";
import { IngestionRequest, IngestionResponse } from "@/types/ingestion";
import {
  DeleteResponse,
  IndexRequest,
  IndexResponse,
  RepositoryStatusResponse,
  SearchRequest,
  SearchResponse,
} from "@/types/rag";

/**
 * Trigger repository archive download, file filtering, and AST parsing.
 */
export async function ingestRepository(
  request: IngestionRequest
): Promise<IngestionResponse> {
  const response = await apiClient.post<IngestionResponse>("/api/ingest", request);
  return response.data;
}

/**
 * Trigger complete ingestion and persistent ChromaDB vector indexing.
 * Uses an extended timeout because ONNX embeddings + repository understanding
 * for medium repositories can exceed the default 45s client timeout.
 */
export async function indexRepository(
  request: IndexRequest
): Promise<IndexResponse> {
  const response = await apiClient.post<IndexResponse>("/api/rag/index", request, {
    timeout: 300000,
  });
  return response.data;
}

/**
 * Query repository indexing status and chunk count.
 */
export async function getRepositoryStatus(params: {
  repo_id?: string;
  repo_url?: string;
}): Promise<RepositoryStatusResponse> {
  const response = await apiClient.get<RepositoryStatusResponse>("/api/rag/status", {
    params,
  });
  return response.data;
}

/**
 * Search indexed code chunks within a repository.
 */
export async function searchRepository(
  request: SearchRequest
): Promise<SearchResponse> {
  const response = await apiClient.post<SearchResponse>("/api/rag/search", request);
  return response.data;
}

/**
 * Delete indexed repository chunks from ChromaDB.
 */
export async function deleteRepositoryIndex(params: {
  repo_id?: string;
  repo_url?: string;
}): Promise<DeleteResponse> {
  const response = await apiClient.delete<DeleteResponse>("/api/rag/repository", { params });
  return response.data;
}

