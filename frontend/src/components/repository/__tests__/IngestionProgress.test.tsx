import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { IngestionProgress } from "../IngestionProgress";
import { IngestionResponse } from "@/types/ingestion";
import { IndexResponse } from "@/types/rag";

const mockIngestionData: IngestionResponse = {
  status: "success",
  repository: {
    owner: "tiangolo",
    name: "fastapi",
    full_name: "tiangolo/fastapi",
    url: "https://github.com/tiangolo/fastapi",
    default_branch: "master",
    description: "FastAPI framework",
    stars: 75000,
    commit_sha: "abcdef123456",
  },
  files_discovered: 120,
  files_selected: 85,
  files_skipped: 35,
  chunks_produced: 260,
  warnings: [],
  duration_ms: 1420,
};

const mockIndexData: IndexResponse = {
  repo_id: "tiangolo/fastapi",
  status: "success",
  chunks_indexed: 260,
  chunks_skipped: 0,
  stale_chunks_purged: 0,
  duration_ms: 850,
};

describe("IngestionProgress component", () => {
  it("renders pipeline steps in ingesting stage with progress bar", () => {
    render(<IngestionProgress stage="ingesting" />);

    expect(screen.getByText(/Ingestion & Indexing Pipeline/i)).toBeInTheDocument();
    expect(screen.getByText(/Syntax-Aware Code Ingestion/i)).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toBeInTheDocument();
    expect(screen.getByText(/Parsing AST Chunks/i)).toBeInTheDocument();
  });

  it("displays real statistics when ingestion and indexing are complete", () => {
    render(
      <IngestionProgress
        stage="ready"
        ingestionData={mockIngestionData}
        indexingData={mockIndexData}
      />
    );

    expect(
      screen.getByText(/Parsed 260 code chunks from 85 selected files \(1420ms\)/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Vectorized and stored 260 chunks in ChromaDB \(850ms\)/i)
    ).toBeInTheDocument();
  });

  it("displays error step when failed at ingestion", () => {
    render(
      <IngestionProgress
        stage="error"
        errorMessage="Repository archive download timed out"
      />
    );

    expect(
      screen.getByText(/Repository archive download timed out/i)
    ).toBeInTheDocument();
  });

  it("does not prematurely mark step 1 as complete during ingesting stage", () => {
    render(<IngestionProgress stage="ingesting" />);

    // Step 1 should be actively validating/requesting, NOT completed
    expect(
      screen.getByText(/Validating GitHub repository accessibility and requesting archive\.\.\./i)
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/Repository URL verified and archive requested safely\./i)
    ).not.toBeInTheDocument();
  });

  it("marks step 1 and step 2 as complete once ingestionData is received", () => {
    render(
      <IngestionProgress
        stage="indexing"
        ingestionData={mockIngestionData}
      />
    );

    // Step 1 is now honestly verified and complete
    expect(
      screen.getByText(/Repository URL verified and archive requested safely\./i)
    ).toBeInTheDocument();
    // Step 2 shows real parsed chunk statistics
    expect(
      screen.getByText(/Parsed 260 code chunks from 85 selected files/i)
    ).toBeInTheDocument();
  });
});

