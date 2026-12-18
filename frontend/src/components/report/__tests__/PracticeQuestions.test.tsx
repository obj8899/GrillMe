import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { PracticeQuestions } from "../PracticeQuestions";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("PracticeQuestions", () => {
  it("renders targeted practice questions with prompts, hints, and weaknesses", () => {
    render(
      <PracticeQuestions questions={mockComprehensiveReport.retry_questions} />
    );

    expect(
      screen.getByText("Targeted Practice & Retry Drill Questions")
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Walk through the thread synchronization model used in SQLiteCheckpointerManager/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Locking vs queueing in SQLite checkpointer/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Review the self\._lock context manager/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText("backend/app/interview/checkpointer.py")
    ).toBeInTheDocument();
  });

  it("returns null when questions list is empty", () => {
    const { container } = render(<PracticeQuestions questions={[]} />);
    expect(container.firstChild).toBeNull();
  });
});

