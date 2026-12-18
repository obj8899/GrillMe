import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter, Routes, Route } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ActiveInterviewPage } from "../ActiveInterviewPage";
import * as interviewApi from "@/api/interview";
import { InterviewResponse } from "@/types/interview";

vi.mock("@/api/interview", () => ({
  createInterview: vi.fn(),
  getInterview: vi.fn(),
  submitAnswer: vi.fn(),
  cancelInterview: vi.fn(),
  resumeInterview: vi.fn(),
}));

const mockInterviewData: InterviewResponse = {
  interview_id: "int_live_123",
  repo_id: "octocat/hello-world",
  status: "waiting_for_answer",
  current_turn: 1,
  max_turns: 3,
  total_turns: 3,
  current_topic: "architecture",
  current_question: "How does the caching tier handle cache invalidation?",
  turns: [],
  latest_evaluation: null,
  final_report: null,
  overall_score: null,
  created_at: "2026-11-14T10:00:00Z",
  updated_at: "2026-11-14T10:00:00Z",
};

function renderWithRoute(interviewId = "int_live_123") {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[`/interview/${interviewId}`]}>
        <Routes>
          <Route path="/interview/:interviewId" element={<ActiveInterviewPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("ActiveInterviewPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("loads and renders active interview question and composer", async () => {
    vi.mocked(interviewApi.getInterview).mockResolvedValue(mockInterviewData);

    renderWithRoute();

    await waitFor(() => {
      expect(screen.getAllByText("octocat/hello-world")[0]).toBeInTheDocument();
    });

    expect(
      screen.getByText("How does the caching tier handle cache invalidation?")
    ).toBeInTheDocument();
    expect(screen.getByText("Question 1 of 3")).toBeInTheDocument();
    expect(screen.getAllByText("Awaiting Answer")[0]).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Submit Answer/i })).toBeInTheDocument();
  });

  it("submits candidate answer and updates state", async () => {
    vi.mocked(interviewApi.getInterview).mockResolvedValue(mockInterviewData);

    const updatedAfterAnswer: InterviewResponse = {
      ...mockInterviewData,
      current_turn: 2,
      current_question: "How do you handle transactional rollback in the worker node?",
      turns: [
        {
          turn_index: 1,
          topic: "architecture",
          question: "How does the caching tier handle cache invalidation?",
          candidate_answer: "We use an event-driven pub/sub invalidation bus.",
          score: 8.0,
          feedback: "Great use of distributed invalidation.",
          is_follow_up: false,
          evaluation: {
            overall_score: 8.0,
            strengths: ["Clear event model"],
          },
        },
      ],
    };

    vi.mocked(interviewApi.submitAnswer).mockResolvedValue(updatedAfterAnswer);

    renderWithRoute();

    await waitFor(() => {
      expect(
        screen.getByText("How does the caching tier handle cache invalidation?")
      ).toBeInTheDocument();
    });

    const textarea = screen.getByRole("textbox", {
      name: /Your technical response to the current question/i,
    });
    fireEvent.change(textarea, {
      target: { value: "We use an event-driven pub/sub invalidation bus." },
    });

    fireEvent.click(screen.getByRole("button", { name: /Submit Answer/i }));

    await waitFor(() => {
      expect(interviewApi.submitAnswer).toHaveBeenCalledWith(
        "int_live_123",
        "We use an event-driven pub/sub invalidation bus."
      );
    });

    // Check that question advanced and previous turn is now in history
    await waitFor(() => {
      expect(
        screen.getByText("How do you handle transactional rollback in the worker node?")
      ).toBeInTheDocument();
    });
    expect(screen.getByText("Question 2 of 3")).toBeInTheDocument();
    expect(screen.getByText("Turn 1")).toBeInTheDocument();
  });

  it("renders completed state banner with score when interview is finished", async () => {
    const completedData: InterviewResponse = {
      ...mockInterviewData,
      status: "completed",
      current_turn: 3,
      current_question: null,
      overall_score: 8.7,
      turns: [
        {
          turn_index: 1,
          topic: "architecture",
          question: "Q1",
          candidate_answer: "A1",
          score: 8.5,
          feedback: "Good",
          is_follow_up: false,
          evaluation: null,
        },
      ],
    };

    vi.mocked(interviewApi.getInterview).mockResolvedValue(completedData);

    renderWithRoute();

    await waitFor(() => {
      expect(screen.getByText("Interview Completed!")).toBeInTheDocument();
    });

    expect(screen.getByText("8.7")).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: /View Final Report/i })[0]).toBeInTheDocument();
  });

  it("allows user to cancel the interview via the confirmation modal", async () => {
    vi.mocked(interviewApi.getInterview).mockResolvedValue(mockInterviewData);

    const cancelledData: InterviewResponse = {
      ...mockInterviewData,
      status: "cancelled",
    };
    vi.mocked(interviewApi.cancelInterview).mockResolvedValue(cancelledData);

    renderWithRoute();

    await waitFor(() => {
      expect(screen.getAllByText("Awaiting Answer")[0]).toBeInTheDocument();
    });

    // Open cancel modal
    fireEvent.click(screen.getByRole("button", { name: /Cancel Session/i }));

    // Confirm cancel in modal
    expect(screen.getByText("End Interview Session?")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^End Interview$/i }));

    await waitFor(() => {
      expect(interviewApi.cancelInterview).toHaveBeenCalledWith("int_live_123");
    });

    // Cancelled banner rendered
    await waitFor(() => {
      expect(screen.getByText("Interview Cancelled")).toBeInTheDocument();
    });
  });

  it("displays error card when backend fetch fails", async () => {
    vi.mocked(interviewApi.getInterview).mockRejectedValue(
      new Error("Session not found (HTTP 404)")
    );

    renderWithRoute("int_missing_404");

    await waitFor(() => {
      expect(screen.getByText("Interview Not Available")).toBeInTheDocument();
    });
    expect(screen.getByText(/Session not found/i)).toBeInTheDocument();
  });
});
