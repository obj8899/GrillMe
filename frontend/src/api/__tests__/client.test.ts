import { describe, it, expect } from "vitest";
import { ApiError, extractErrorMessage } from "../client";
import { AxiosError } from "axios";

describe("API client error normalization", () => {
  it("correctly identifies error categories via getters", () => {
    const notFound = new ApiError(404, "Session not found");
    expect(notFound.isNotFound).toBe(true);
    expect(notFound.isConflict).toBe(false);

    const conflict = new ApiError(409, "Already answered");
    expect(conflict.isConflict).toBe(true);
    expect(conflict.isNotFound).toBe(false);

    const validation = new ApiError(422, "Invalid schema");
    expect(validation.isValidationError).toBe(true);

    const serverErr = new ApiError(500, "Internal error");
    expect(serverErr.isServerError).toBe(true);

    const netErr = new ApiError(0, "Network error");
    expect(netErr.isNetworkError).toBe(true);
  });

  it("extracts detail message from ApiError and Error objects", () => {
    const apiErr = new ApiError(400, "Invalid repository URL");
    expect(extractErrorMessage(apiErr)).toBe("Invalid repository URL");

    const stdErr = new Error("General error message");
    expect(extractErrorMessage(stdErr)).toBe("General error message");
  });

  it("extracts detail from simulated AxiosError responses", () => {
    const axiosErr = new AxiosError("Request failed");
    axiosErr.response = {
      data: { detail: "Custom backend error detail" },
      status: 400,
      statusText: "Bad Request",
      headers: {},
      config: {} as any,
    };

    expect(extractErrorMessage(axiosErr)).toBe("Custom backend error detail");
  });
});

