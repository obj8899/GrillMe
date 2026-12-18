import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { InterviewConfigurationPage } from "../InterviewConfigurationPage";
import { useSessionStore } from "@/store/sessionStore";
import * as interviewApi from "@/api/interview";

vi.mock("@/api/interview", () => ({
  createInterview: vi.fn(),
  getInterview: vi.fn(),
  submitAnswer: vi.fn(),
  cancelInterview: vi.fn(),
  resumeInterview: vi.fn(),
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
      <MemoryRouter initialEntries={["/configure"]}>
        {ui}
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("InterviewConfigurationPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useSessionStore.setState({
      activeRepository: null,
      activeInterviewId: null,
      recentSessions: [],
    });
  });

  it("renders setup prompt when no active repository is present", () => {
    renderWithProviders(<InterviewConfigurationPage />);

    expect(screen.getByText("Repository Setup Required")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Setup & Index Repository/i })
    ).toBeInTheDocument();
  });

  it("renders configuration form when active repository is in store", () => {
    useSessionStore.setState({
      activeRepository: {
        repo_id: "testowner/my-backend",
        repo_url: "https://github.com/testowner/my-backend",
        full_name: "testowner/my-backend",
        total_chunks: 85,
        languages: ["Python"],
      },
    });

    renderWithProviders(<InterviewConfigurationPage />);

    expect(screen.getByText("testowner/my-backend")).toBeInTheDocument();
    expect(screen.getByText("System Design & Architecture")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Begin Technical Interview/i })
    ).toBeInTheDocument();
  });

  it("initializes interview and navigates to active interview workspace on submit", async () => {
    useSessionStore.setState({
      activeRepository: {
        repo_id: "testowner/my-backend",
        repo_url: "https://github.com/testowner/my-backend",
        full_name: "testowner/my-backend",
        total_chunks: 85,
      },
    });

    vi.mocked(interviewApi.createInterview).mockResolvedValue({
      interview_id: "int_created_999",
      repo_id: "testowner/my-backend",
      status: "waiting_for_answer",
      current_turn: 1,
      max_turns: 5,
      total_turns: 5,
      current_topic: "system_design",
      current_question: "Explain your database isolation level choices.",
      turns: [],
      latest_evaluation: null,
      final_report: null,
      overall_score: null,
      created_at: "2026-11-14T10:00:00Z",
      updated_at: "2026-11-14T10:00:00Z",
    });

    renderWithProviders(<InterviewConfigurationPage />);

    fireEvent.click(
      screen.getByRole("button", { name: /Begin Technical Interview/i })
    );

    await waitFor(() => {
      expect(interviewApi.createInterview).toHaveBeenCalledTimes(1);
    });

    expect(mockNavigate).toHaveBeenCalledWith("/interview/int_created_999");
    expect(useSessionStore.getState().activeInterviewId).toBe("int_created_999");
  });

  it("displays error message if initialization fails", async () => {
    useSessionStore.setState({
      activeRepository: {
        repo_id: "testowner/my-backend",
        repo_url: "https://github.com/testowner/my-backend",
        full_name: "testowner/my-backend",
      },
    });

    vi.mocked(interviewApi.createInterview).mockRejectedValue(
      new Error("Target repository index is corrupt")
    );

    renderWithProviders(<InterviewConfigurationPage />);

    fireEvent.click(
      screen.getByRole("button", { name: /Begin Technical Interview/i })
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });

    expect(screen.getByText(/Target repository index is corrupt/i)).toBeInTheDocument();
  });
});

