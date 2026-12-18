import { describe, it, expect, vi } from "vitest";
import { checkBackendHealth } from "../health";
import { apiClient } from "../client";

describe("Health API client", () => {
  it("successfully fetches backend health status", async () => {
    const mockHealth = {
      status: "healthy",
      service: "grillme-backend",
      version: "0.1.0",
      environment: "development",
    };

    vi.spyOn(apiClient, "get").mockResolvedValueOnce({ data: mockHealth });

    const result = await checkBackendHealth();
    expect(result.status).toBe("healthy");
    expect(result.version).toBe("0.1.0");
  });

  it("propagates error on network failure", async () => {
    vi.spyOn(apiClient, "get").mockRejectedValueOnce(new Error("Network Error"));

    await expect(checkBackendHealth()).rejects.toThrow("Network Error");
  });
});

