import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { OverallScoreCard } from "../OverallScoreCard";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("OverallScoreCard", () => {
  it("renders overall score, performance band badge, and executive assessment", () => {
    render(<OverallScoreCard report={mockComprehensiveReport} />);

    expect(screen.getByText("8.4")).toBeInTheDocument();
    expect(screen.getByText("/ 10.0")).toBeInTheDocument();
    expect(screen.getByText("Proficient")).toBeInTheDocument();
    expect(
      screen.getByText(/Candidate demonstrated proficient architectural understanding/i)
    ).toBeInTheDocument();
  });

  it("renders primary strengths and critical growth areas", () => {
    render(<OverallScoreCard report={mockComprehensiveReport} />);

    expect(screen.getByText("Primary Technical Strengths")).toBeInTheDocument();
    expect(
      screen.getByText("Clean separation between ingestion parsing and embedding generation")
    ).toBeInTheDocument();

    expect(screen.getByText("Critical Growth & Improvement Areas")).toBeInTheDocument();
    expect(
      screen.getByText("Clarify concurrency locking patterns during vector store indexing")
    ).toBeInTheDocument();
  });
});

