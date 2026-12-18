import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { RepositoryErrorState } from "../RepositoryErrorState";
import { ApiError } from "@/api/client";

describe("RepositoryErrorState component", () => {
  it("renders network error and troubleshooting tip", () => {
    const networkError = new ApiError(0, "Network connection error");

    render(
      <RepositoryErrorState
        error={networkError}
        failedStep="ingestion"
        onRetry={vi.fn()}
        onReset={vi.fn()}
      />
    );

    expect(screen.getByText(/Backend Unreachable/i)).toBeInTheDocument();
    expect(screen.getByText(/uvicorn backend\.app\.main:app/i)).toBeInTheDocument();
  });

  it("renders 404 repository not found message", () => {
    const notFoundError = new ApiError(404, "Repository 'owner/missing' not found");

    render(
      <RepositoryErrorState
        error={notFoundError}
        failedStep="ingestion"
        onRetry={vi.fn()}
        onReset={vi.fn()}
      />
    );

    expect(screen.getByText(/Repository Not Found/i)).toBeInTheDocument();
    expect(
      screen.getByText(/supports public repositories only/i)
    ).toBeInTheDocument();
  });

  it("handles retry and reset interactions", () => {
    const handleRetry = vi.fn();
    const handleReset = vi.fn();

    render(
      <RepositoryErrorState
        error={new Error("Embedding calculation failure")}
        failedStep="indexing"
        onRetry={handleRetry}
        onReset={handleReset}
      />
    );

    const retryBtn = screen.getByRole("button", { name: /Retry vector indexing/i });
    fireEvent.click(retryBtn);
    expect(handleRetry).toHaveBeenCalledTimes(1);

    const resetBtn = screen.getByRole("button", { name: /Change Repository/i });
    fireEvent.click(resetBtn);
    expect(handleReset).toHaveBeenCalledTimes(1);
  });
});

