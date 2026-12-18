import { describe, it, expect } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { TurnScorecards } from "../TurnScorecards";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("TurnScorecards", () => {
  it("renders turn scorecards with question, answer excerpt, and score", () => {
    render(
      <TurnScorecards scorecards={mockComprehensiveReport.turn_scorecards} />
    );

    expect(screen.getByText("Chronological Turn Scorecards")).toBeInTheDocument();
    expect(screen.getByText("Turn 1")).toBeInTheDocument();
    expect(screen.getByText("8.5 / 10")).toBeInTheDocument();
    expect(
      screen.getByText(/Explain the architectural boundaries between ingestion and RAG/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/We decouple ingestion from vector storage using strict data models/i)
    ).toBeInTheDocument();
  });

  it("toggles collapse/expand on header click", () => {
    render(
      <TurnScorecards scorecards={mockComprehensiveReport.turn_scorecards} />
    );

    expect(screen.getByText("Hide")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Turn 1/i }));
    expect(screen.getByText("Details")).toBeInTheDocument();
  });

  it("returns null when scorecards list is empty", () => {
    const { container } = render(<TurnScorecards scorecards={[]} />);
    expect(container.firstChild).toBeNull();
  });
});

