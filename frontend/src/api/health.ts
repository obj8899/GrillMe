import { apiClient } from "./client";
import { HealthResponse } from "@/types/api";

/**
 * Fetch backend API health status.
 */
export async function checkBackendHealth(): Promise<HealthResponse> {
  const response = await apiClient.get<HealthResponse>("/api/health");
  return response.data;
}

