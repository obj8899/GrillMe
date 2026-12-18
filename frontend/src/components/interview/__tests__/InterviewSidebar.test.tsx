import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { InterviewSidebar } from "../InterviewSidebar";
import { InterviewResponse } from "@/types/interview";
import { ReadyRepository } from "@/store/sessionStore";

const mockInterview: InterviewResponse = {
  interview_id: "int_abc123",
  repo_id: "octocat/hello-world",
  status: "waiting_for_answer",
  current_turn: 2,
  max_turns: 5,
  total_turns: 5,
  current_topic: "system_design",
  current_question: "Sample question",
  turns: [],
  latest_evaluation: null,
  final_report: null,
  overall_score: null,
  created_at: "2026-11-14T10:00:00Z",
  updated_at: "2026-11-14T10:05:00Z",
};

const mockRepo: ReadyRepository = {
  repo_id: "octocat/hello-world",
  repo_url: "https://github.com/octocat/hello-world",
  full_name: "octocat/hello-world",
  total_chunks: 120,
  languages: ["Python", "Rust"],
};

describe("InterviewSidebar", () => {
  it("renders session overview, repo context, and progress", () => {
    const onCancelClick = vi.fn();
    render(
      <MemoryRouter>
        <InterviewSidebar
          interview={mockInterview}
          repository={mockRepo}
          onCancelClick={onCancelClick}
        />
      </MemoryRouter>
    );

    expect(screen.getByText("int_abc123")).toBeInTheDocument();
    expect(screen.getByText("2 of 5")).toBeInTheDocument();
    expect(screen.getByText("octocat/hello-world")).toBeInTheDocument();
    expect(screen.getByText("120")).toBeInTheDocument();
    expect(screen.getByText("Python")).toBeInTheDocument();
    expect(screen.getByText("Rust")).toBeInTheDocument();

    const cancelBtn = screen.getByRole("button", { name: /End Interview Session/i });
    fireEvent.click(cancelBtn);
    expect(onCancelClick).toHaveBeenCalledTimes(1);
  });

  it("renders 'View Performance Report' CTA when interview is completed", () => {
    const completedInterview: InterviewResponse = {
      ...mockInterview,
      status: "completed",
      overall_score: 8.8,
    };

    render(
      <MemoryRouter>
        <InterviewSidebar
          interview={completedInterview}
          repository={mockRepo}
          onCancelClick={vi.fn()}
        />
      </MemoryRouter>
    );

    expect(
      screen.getByRole("link", { name: /View Performance Report/i })
    ).toBeInTheDocument();
  });
});
