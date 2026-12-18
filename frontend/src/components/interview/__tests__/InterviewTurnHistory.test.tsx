import { describe, it, expect } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { InterviewTurnHistory } from "../InterviewTurnHistory";
import { TurnResponse } from "@/types/interview";

const mockTurns: TurnResponse[] = [
  {
    turn_index: 1,
    topic: "system_design",
    question: "How does the ingestion service partition large repositories?",
    candidate_answer: "We use chunk partitioning by language AST and batching.",
    score: 8.5,
    feedback: "Solid understanding of language AST partitioning.",
    is_follow_up: false,
    evaluation: {
      overall_score: 8.5,
      strengths: ["Clear explanation of AST parsing", "Awareness of batch sizes"],
      weaknesses: ["Did not address disk space constraints"],
      citations: [
        {
          file_path: "backend/app/ingestion/chunker.py",
          start_line: 45,
          end_line: 60,
          snippet: "def chunk_file(file_content: str): ...",
        },
      ],
    },
  },
];

describe("InterviewTurnHistory", () => {
  it("renders completed turn details, answer, score, and evaluation", () => {
    render(<InterviewTurnHistory turns={mockTurns} />);

    expect(screen.getByText(/Interview History/i)).toBeInTheDocument();
    expect(screen.getByText("Turn 1")).toBeInTheDocument();
    expect(screen.getByText("8.5 / 10")).toBeInTheDocument();
    expect(
      screen.getByText("How does the ingestion service partition large repositories?")
    ).toBeInTheDocument();
    expect(
      screen.getByText("We use chunk partitioning by language AST and batching.")
    ).toBeInTheDocument();
    expect(screen.getByText("Clear explanation of AST parsing")).toBeInTheDocument();
    expect(
      screen.getAllByText("backend/app/ingestion/chunker.py")[0]
    ).toBeInTheDocument();
  });

  it("toggles collapse/expand on header click", () => {
    render(<InterviewTurnHistory turns={mockTurns} />);

    expect(screen.getByText("Hide Details")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Turn 1/i }));

    expect(screen.getByText("Show Details")).toBeInTheDocument();
  });

  it("returns null when turns list is empty", () => {
    const { container } = render(<InterviewTurnHistory turns={[]} />);
    expect(container.firstChild).toBeNull();
  });
});
