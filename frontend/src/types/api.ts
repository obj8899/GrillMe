/**
 * Common API error and status contracts.
 */

export interface ApiErrorResponse {
  detail: string | { message?: string; msg?: string; [key: string]: unknown };
  status?: number;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
}

export type ConnectionStatus = "checking" | "connected" | "disconnected";

