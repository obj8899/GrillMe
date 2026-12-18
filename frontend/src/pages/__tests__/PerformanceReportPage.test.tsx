import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Routes, Route } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { PerformanceReportPage } from "../PerformanceReportPage";
import * as reportApi from "@/api/report";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

vi.mock("@/api/report", () => ({
  getReportJson: vi.fn(),
  getReportMarkdown: vi.fn(),
}));

function renderWithRoute(interviewId = "int_report_test_001") {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[`/report/${interviewId}`]}>
        <Routes>
          <Route path="/report/:interviewId" element={<PerformanceReportPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("PerformanceReportPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("loads and renders full comprehensive performance report", async () => {
    vi.mocked(reportApi.getReportJson).mockResolvedValue(mockComprehensiveReport);

    renderWithRoute();

    await waitFor(() => {
      expect(screen.getByText("Technical Performance Report")).toBeInTheDocument();
    });

    expect(screen.getByText("octocat/hello-world")).toBeInTheDocument();
    expect(screen.getByText("8.4")).toBeInTheDocument();
    expect(screen.getAllByText("Proficient")[0]).toBeInTheDocument();
    expect(screen.getByText("Rubric Dimensional Analysis")).toBeInTheDocument();
    expect(screen.getByText("Architectural Component & Topic Analysis")).toBeInTheDocument();
    expect(screen.getByText("Repository Grounding & Evidence Highlights")).toBeInTheDocument();
    expect(screen.getByText("Codebase Discrepancies & Contradictions")).toBeInTheDocument();
    expect(screen.getByText("Chronological Turn Scorecards")).toBeInTheDocument();
    expect(screen.getByText("Personalized Actionable Recommendations")).toBeInTheDocument();
    expect(screen.getByText("Targeted Practice & Retry Drill Questions")).toBeInTheDocument();
  });

  it("displays in-progress message when interview is not completed (HTTP 409)", async () => {
    vi.mocked(reportApi.getReportJson).mockRejectedValue(
      new Error("Request failed with status code 409 (Interview in progress)")
    );

    renderWithRoute("int_in_progress");

    await waitFor(() => {
      expect(screen.getByText("Interview In Progress")).toBeInTheDocument();
    });

    expect(
      screen.getByText(/The comprehensive performance report is synthesized only after all interview turns are completed/i)
    ).toBeInTheDocument();

    expect(
      screen.getByRole("link", { name: /Return to Active Interview/i })
    ).toHaveAttribute("href", "/interview/int_in_progress");
  });

  it("displays report not found message when interview does not exist (HTTP 404)", async () => {
    vi.mocked(reportApi.getReportJson).mockRejectedValue(
      new Error("Request failed with status code 404 (Report Not Found)")
    );

    renderWithRoute("int_missing_404");

    await waitFor(() => {
      expect(screen.getByText("Report Not Found")).toBeInTheDocument();
    });

    expect(
      screen.getByRole("link", { name: /Browse Session History/i })
    ).toHaveAttribute("href", "/history");
  });

  it("displays failure card with retry button on general server failure", async () => {
    vi.mocked(reportApi.getReportJson).mockRejectedValue(
      new Error("Server error 500: Database connection failed")
    );

    renderWithRoute();

    await waitFor(() => {
      expect(screen.getByText("Report Retrieval Failed")).toBeInTheDocument();
    });

    expect(
      screen.getByRole("button", { name: /Retry Connection/i })
    ).toBeInTheDocument();
  });
});
