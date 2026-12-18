import axios, { AxiosError, AxiosInstance, AxiosResponse } from "axios";

/**
 * Normalized application API error.
 */
export class ApiError extends Error {
  public status: number;
  public detail: string;
  public raw: unknown;

  constructor(status: number, message: string, raw?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = message;
    this.raw = raw;
  }

  get isNotFound(): boolean {
    return this.status === 404;
  }

  get isConflict(): boolean {
    return this.status === 409;
  }

  get isValidationError(): boolean {
    return this.status === 400 || this.status === 422;
  }

  get isServerError(): boolean {
    return this.status >= 500;
  }

  get isNetworkError(): boolean {
    return this.status === 0;
  }
}

/**
 * Extract human-readable error message from backend error responses.
 */
export function extractErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.detail;
  }

  if (axios.isAxiosError(error)) {
    const data = error.response?.data;
    if (data) {
      if (typeof data === "string") return data;
      if (typeof data.detail === "string") return data.detail;
      if (typeof data.detail === "object" && data.detail !== null) {
        return JSON.stringify(data.detail);
      }
      if (typeof data.message === "string") return data.message;
    }
    if (error.code === "ECONNABORTED") return "Request timed out. Please try again.";
    if (error.message === "Network Error") return "Network error: Unable to connect to GrillMe backend.";
    return error.message;
  }

  if (error instanceof Error) {
    return error.message;
  }

  return "An unexpected error occurred.";
}

const baseURL = import.meta.env.VITE_API_BASE_URL || "";

/**
 * Centralized Axios client instance.
 */
export const apiClient: AxiosInstance = axios.create({
  baseURL,
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 45000, // 45 seconds for heavy AST / embedding tasks
});

// Response interceptor to normalize errors into ApiError instances
apiClient.interceptors.response.use(
  (response: AxiosResponse) => response,
  (error: AxiosError) => {
    if (error.response) {
      const status = error.response.status;
      const message = extractErrorMessage(error);
      return Promise.reject(new ApiError(status, message, error.response.data));
    }
    if (error.request) {
      return Promise.reject(
        new ApiError(0, "Unable to reach the backend server. Is GrillMe running on 127.0.0.1:8000?", error)
      );
    }
    return Promise.reject(new ApiError(-1, error.message, error));
  }
);

