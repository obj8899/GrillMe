import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { InterviewHistoryPage } from "../InterviewHistoryPage";
import { useSessionStore } from "@/store/sessionStore";

describe("InterviewHistoryPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useSessionStore.setState({
      recentSessions: [],
      activeInterviewId: null,
      activeRepository: null,
    });
  });

  it("renders empty state and browser-local disclosure when no sessions exist", () => {
    render(
      <MemoryRouter>
        <InterviewHistoryPage />
      </MemoryRouter>
    );

    expect(screen.getByText("Interview Session History")).toBeInTheDocument();
    expect(screen.getByText("No Local Sessions Found")).toBeInTheDocument();
    expect(
      screen.getByText(/Interview sessions are stored locally in this browser's storage/i)
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Setup & Index Repository/i })
    ).toHaveAttribute("href", "/setup");
  });

  it("renders list of saved sessions with status badges and action links", () => {
    useSessionStore.setState({
      recentSessions: [
        {
          interview_id: "int_completed_001",
          repo_id: "facebook/react",
          candidate_id: "alice_dev",
          created_at: "2026-11-14T09:00:00Z",
          status: "completed",
          overall_score: 9.1,
          performance_band: "exceptional",
          interview_type: "system_design",
          difficulty: "senior",
        },
        {
          interview_id: "int_active_002",
          repo_id: "pallets/flask",
          created_at: "2026-11-14T11:00:00Z",
          status: "waiting_for_answer",
          interview_type: "codebase_walkthrough",
          difficulty: "medium",
        },
      ],
    });

    render(
      <MemoryRouter>
        <InterviewHistoryPage />
      </MemoryRouter>
    );

    expect(screen.getByText("facebook/react")).toBeInTheDocument();
    expect(screen.getByText("Completed")).toBeInTheDocument();
    expect(screen.getByText("9.1")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /View Report/i })).toHaveAttribute(
      "href",
      "/report/int_completed_001"
    );

    expect(screen.getByText("pallets/flask")).toBeInTheDocument();
    expect(screen.getByText("Awaiting Answer")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Continue/i })).toHaveAttribute(
      "href",
      "/interview/int_active_002"
    );
  });

  it("allows removing a single session from history", () => {
    useSessionStore.setState({
      recentSessions: [
        {
          interview_id: "int_remove_me",
          repo_id: "test/repo",
          created_at: "2026-11-14T10:00:00Z",
          status: "cancelled",
        },
      ],
    });

    render(
      <MemoryRouter>
        <InterviewHistoryPage />
      </MemoryRouter>
    );

    expect(screen.getByText("test/repo")).toBeInTheDocument();

    const removeBtn = screen.getByRole("button", {
      name: /Remove session from history list/i,
    });
    fireEvent.click(removeBtn);

    expect(screen.queryByText("test/repo")).not.toBeInTheDocument();
    expect(screen.getByText("No Local Sessions Found")).toBeInTheDocument();
  });

  it("allows clearing all local sessions", () => {
    // Mock window.confirm
    vi.spyOn(window, "confirm").mockReturnValue(true);

    useSessionStore.setState({
      recentSessions: [
        {
          interview_id: "int_1",
          repo_id: "repo/one",
          created_at: "2026-11-14T10:00:00Z",
          status: "completed",
        },
        {
          interview_id: "int_2",
          repo_id: "repo/two",
          created_at: "2026-11-14T10:30:00Z",
          status: "completed",
        },
      ],
    });

    render(
      <MemoryRouter>
        <InterviewHistoryPage />
      </MemoryRouter>
    );

    expect(screen.getByText("repo/one")).toBeInTheDocument();
    expect(screen.getByText("repo/two")).toBeInTheDocument();

    const clearBtn = screen.getByRole("button", { name: /Clear Local History/i });
    fireEvent.click(clearBtn);

    expect(screen.getByText("No Local Sessions Found")).toBeInTheDocument();
    expect(useSessionStore.getState().recentSessions.length).toBe(0);
  });
});

