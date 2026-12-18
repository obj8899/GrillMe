import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { InterviewConfigForm } from "../InterviewConfigForm";
import { ReadyRepository } from "@/store/sessionStore";

const mockRepo: ReadyRepository = {
  repo_id: "octocat/hello-world",
  repo_url: "https://github.com/octocat/hello-world",
  full_name: "octocat/hello-world",
  default_branch: "main",
  total_chunks: 42,
  languages: ["Python", "TypeScript"],
};

describe("InterviewConfigForm", () => {
  it("renders repository metadata banner and track options", () => {
    const onSubmit = vi.fn();
    render(<InterviewConfigForm repository={mockRepo} onSubmit={onSubmit} />);

    expect(screen.getByText("octocat/hello-world")).toBeInTheDocument();
    expect(screen.getByText("Ground-Truth Ready")).toBeInTheDocument();
    expect(screen.getByText("System Design & Architecture")).toBeInTheDocument();
    expect(screen.getByText("Architecture & Component Boundaries")).toBeInTheDocument();
    expect(screen.getByText("Codebase Walkthrough & Internals")).toBeInTheDocument();
  });

  it("submits configuration when form is submitted", () => {
    const onSubmit = vi.fn();
    render(<InterviewConfigForm repository={mockRepo} onSubmit={onSubmit} />);

    // Select Senior difficulty
    fireEvent.click(screen.getByText("Senior"));

    // Select 3 questions count
    fireEvent.click(screen.getByText("Quick Drill"));

    // Submit form
    fireEvent.click(screen.getByRole("button", { name: /Begin Technical Interview/i }));

    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit).toHaveBeenCalledWith(
      expect.objectContaining({
        repo_id: "octocat/hello-world",
        difficulty: "senior",
        max_turns: 3,
        interview_type: "system_design",
      })
    );
  });

  it("handles optional candidate_id and initial_topic inputs", () => {
    const onSubmit = vi.fn();
    render(<InterviewConfigForm repository={mockRepo} onSubmit={onSubmit} />);

    const topicInput = screen.getByLabelText(/Initial Focus Area/i);
    const candidateInput = screen.getByLabelText(/Candidate Name/i);

    fireEvent.change(topicInput, { target: { value: "Authentication & JWT" } });
    fireEvent.change(candidateInput, { target: { value: "test_dev_01" } });

    fireEvent.click(screen.getByRole("button", { name: /Begin Technical Interview/i }));

    expect(onSubmit).toHaveBeenCalledWith(
      expect.objectContaining({
        initial_topic: "Authentication & JWT",
        candidate_id: "test_dev_01",
      })
    );
  });
});
