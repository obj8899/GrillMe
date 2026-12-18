import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { RepositoryReadyCard } from "../RepositoryReadyCard";
import { RepoMetadata, IngestionResponse } from "@/types/ingestion";
import { IndexResponse, RepositoryStatusResponse } from "@/types/rag";

const mockRepo: RepoMetadata = {
  owner: "tiangolo",
  name: "fastapi",
  full_name: "tiangolo/fastapi",
  url: "https://github.com/tiangolo/fastapi",
  default_branch: "master",
  description: "FastAPI framework, high performance, easy to learn.",
  stars: 75000,
  commit_sha: "7c8f9b234567",
};

const mockIngestion: IngestionResponse = {
  status: "success",
  repository: mockRepo,
  files_discovered: 120,
  files_selected: 85,
  files_skipped: 35,
  chunks_produced: 260,
  warnings: ["Skipped test directory according to filter policy"],
  duration_ms: 1250,
};

const mockIndex: IndexResponse = {
  repo_id: "tiangolo/fastapi",
  status: "success",
  chunks_indexed: 260,
  chunks_skipped: 0,
  stale_chunks_purged: 0,
  duration_ms: 820,
};

const mockStatus: RepositoryStatusResponse = {
  repo_id: "tiangolo/fastapi",
  is_indexed: true,
  total_chunks: 260,
  languages: ["python"],
};

describe("RepositoryReadyCard component", () => {
  it("renders repository metadata, stats, and warning notices", () => {
    render(
      <RepositoryReadyCard
        repository={mockRepo}
        ingestionData={mockIngestion}
        indexingData={mockIndex}
        statusData={mockStatus}
        onContinue={vi.fn()}
        onReset={vi.fn()}
      />
    );

    expect(screen.getByText("tiangolo/fastapi")).toBeInTheDocument();
    expect(screen.getByText(/Ready for Interview/i)).toBeInTheDocument();
    expect(screen.getByText("master")).toBeInTheDocument();
    expect(screen.getByText(/75,000 stars/i)).toBeInTheDocument();
    expect(screen.getByText("7c8f9b2")).toBeInTheDocument();

    // Stats
    expect(screen.getByText("85")).toBeInTheDocument(); // files selected
    expect(screen.getAllByText("260").length).toBeGreaterThanOrEqual(1); // chunks
    expect(screen.getByText("python")).toBeInTheDocument(); // languages

    // Warning
    expect(
      screen.getByText(/Skipped test directory according to filter policy/i)
    ).toBeInTheDocument();
  });

  it("handles continue and reset button clicks", () => {
    const handleContinue = vi.fn();
    const handleReset = vi.fn();

    render(
      <RepositoryReadyCard
        repository={mockRepo}
        ingestionData={mockIngestion}
        indexingData={mockIndex}
        statusData={mockStatus}
        onContinue={handleContinue}
        onReset={handleReset}
      />
    );

    const continueBtn = screen.getByRole("button", {
      name: /Configure Technical Interview/i,
    });
    fireEvent.click(continueBtn);
    expect(handleContinue).toHaveBeenCalledTimes(1);

    const resetBtn = screen.getByRole("button", {
      name: /Index Another Repository/i,
    });
    fireEvent.click(resetBtn);
    expect(handleReset).toHaveBeenCalledTimes(1);
  });
});

