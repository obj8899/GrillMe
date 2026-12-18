import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { RepositorySetupPage } from "../RepositorySetupPage";
import * as ingestionApi from "@/api/ingestion";
import { ApiError } from "@/api/client";

// Mock API functions
vi.mock("@/api/ingestion", () => ({
  ingestRepository: vi.fn(),
  indexRepository: vi.fn(),
  getRepositoryStatus: vi.fn(),
}));

const mockNavigate = vi.fn();
vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual("react-router-dom");
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

function renderWithProviders(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/setup"]}>
        {ui}
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("RepositorySetupPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders page title and initial submission form", () => {
    renderWithProviders(<RepositorySetupPage />);

    expect(screen.getByText(/Repository Ingestion & Indexing/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/GitHub Repository URL/i)).toBeInTheDocument();
  });

  it("executes full ingestion and indexing pipeline to ready state", async () => {
    // 1. Mock status check: not indexed yet
    vi.mocked(ingestionApi.getRepositoryStatus).mockResolvedValueOnce({
      repo_id: "tiangolo/fastapi",
      is_indexed: false,
      total_chunks: 0,
      languages: [],
    });

    // 2. Mock ingestion success
    vi.mocked(ingestionApi.ingestRepository).mockResolvedValueOnce({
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
      files_discovered: 100,
      files_selected: 80,
      files_skipped: 20,
      chunks_produced: 250,
      warnings: [],
      duration_ms: 1200,
    });

    // 3. Mock indexing success
    vi.mocked(ingestionApi.indexRepository).mockResolvedValueOnce({
      repo_id: "tiangolo/fastapi",
      status: "success",
      chunks_indexed: 250,
      chunks_skipped: 0,
      stale_chunks_purged: 0,
      duration_ms: 800,
    });

    renderWithProviders(<RepositorySetupPage />);

    // Fill form and submit
    const input = screen.getByLabelText(/GitHub Repository URL/i);
    fireEvent.change(input, {
      target: { value: "https://github.com/tiangolo/fastapi" },
    });

    const submitBtn = screen.getByRole("button", {
      name: /Analyze & Index Repository/i,
    });
    fireEvent.click(submitBtn);

    // Wait for pipeline to reach ready state
    await waitFor(() => {
      expect(screen.getByText(/Ready for Interview/i)).toBeInTheDocument();
    });

    expect(screen.getByText("tiangolo/fastapi")).toBeInTheDocument();
    expect(screen.getByText("80")).toBeInTheDocument(); // files
    expect(screen.getAllByText("250").length).toBeGreaterThanOrEqual(1); // chunks

    // Click continue to interview configuration
    const continueBtn = screen.getByRole("button", {
      name: /Configure Technical Interview/i,
    });
    fireEvent.click(continueBtn);
    expect(mockNavigate).toHaveBeenCalledWith("/configure");
  });

  it("detects already indexed repository and allows using existing index", async () => {
    vi.mocked(ingestionApi.getRepositoryStatus).mockResolvedValueOnce({
      repo_id: "octocat/hello-world",
      is_indexed: true,
      total_chunks: 15,
      languages: ["python"],
    });

    renderWithProviders(<RepositorySetupPage />);

    const input = screen.getByLabelText(/GitHub Repository URL/i);
    fireEvent.change(input, {
      target: { value: "https://github.com/octocat/hello-world" },
    });

    const submitBtn = screen.getByRole("button", {
      name: /Analyze & Index Repository/i,
    });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(screen.getByText(/Repository Already Indexed/i)).toBeInTheDocument();
    });

    expect(screen.getByText("15")).toBeInTheDocument();

    // Use existing index
    const useExistingBtn = screen.getByRole("button", {
      name: /Use Existing Index/i,
    });
    fireEvent.click(useExistingBtn);

    expect(screen.getByText(/Ready for Interview/i)).toBeInTheDocument();
  });

  it("handles ingestion failure and allows successful retry", async () => {
    vi.mocked(ingestionApi.getRepositoryStatus).mockResolvedValueOnce({
      repo_id: "owner/repo",
      is_indexed: false,
      total_chunks: 0,
      languages: [],
    });

    // Ingestion fails first time
    vi.mocked(ingestionApi.ingestRepository).mockRejectedValueOnce(
      new ApiError(404, "Repository 'owner/repo' not found")
    );

    renderWithProviders(<RepositorySetupPage />);

    const input = screen.getByLabelText(/GitHub Repository URL/i);
    fireEvent.change(input, {
      target: { value: "https://github.com/owner/repo" },
    });

    const submitBtn = screen.getByRole("button", {
      name: /Analyze & Index Repository/i,
    });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(screen.getByText(/Repository Not Found/i)).toBeInTheDocument();
    });

    expect(screen.getByRole("button", { name: /Retry code parsing/i })).toBeInTheDocument();

    // Mock successful retry
    vi.mocked(ingestionApi.ingestRepository).mockResolvedValueOnce({
      status: "success",
      repository: {
        owner: "owner",
        name: "repo",
        full_name: "owner/repo",
        url: "https://github.com/owner/repo",
        default_branch: "main",
        description: "Recovered repo",
        stars: 10,
        commit_sha: "11223344",
      },
      files_discovered: 5,
      files_selected: 5,
      files_skipped: 0,
      chunks_produced: 12,
      warnings: [],
      duration_ms: 500,
    });

    vi.mocked(ingestionApi.indexRepository).mockResolvedValueOnce({
      repo_id: "owner/repo",
      status: "success",
      chunks_indexed: 12,
      chunks_skipped: 0,
      stale_chunks_purged: 0,
      duration_ms: 300,
    });

    const retryBtn = screen.getByRole("button", { name: /Retry code parsing/i });
    fireEvent.click(retryBtn);

    await waitFor(() => {
      expect(screen.getByText(/Ready for Interview/i)).toBeInTheDocument();
    });
  });
});

