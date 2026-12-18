import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { InterviewStatusBadge } from "../InterviewStatusBadge";

describe("InterviewStatusBadge", () => {
  it("renders 'Awaiting Answer' for waiting_for_answer status", () => {
    render(<InterviewStatusBadge status="waiting_for_answer" />);
    expect(screen.getByText("Awaiting Answer")).toBeInTheDocument();
  });

  it("renders 'Completed' for completed status", () => {
    render(<InterviewStatusBadge status="completed" />);
    expect(screen.getByText("Completed")).toBeInTheDocument();
  });

  it("renders 'Cancelled' for cancelled status", () => {
    render(<InterviewStatusBadge status="cancelled" />);
    expect(screen.getByText("Cancelled")).toBeInTheDocument();
  });

  it("renders 'In Progress' for in_progress status", () => {
    render(<InterviewStatusBadge status="in_progress" />);
    expect(screen.getByText("In Progress")).toBeInTheDocument();
  });

  it("renders 'Initialized' for created status", () => {
    render(<InterviewStatusBadge status="created" />);
    expect(screen.getByText("Initialized")).toBeInTheDocument();
  });
});
