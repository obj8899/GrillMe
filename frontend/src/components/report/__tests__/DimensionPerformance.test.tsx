import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { DimensionPerformance } from "../DimensionPerformance";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("DimensionPerformance", () => {
  it("renders dimension cards with mapped names, scores, and progress bars", () => {
    render(
      <DimensionPerformance
        dimensions={mockComprehensiveReport.dimensional_breakdown}
      />
    );

    expect(screen.getByText("Rubric Dimensional Analysis")).toBeInTheDocument();
    expect(screen.getByText("Technical Accuracy")).toBeInTheDocument();
    expect(screen.getByText("8.4 / 10.0")).toBeInTheDocument();
    expect(screen.getByText("(4.2 / 5.0)")).toBeInTheDocument();
    expect(screen.getByText("Implementation Depth")).toBeInTheDocument();
    expect(screen.getByText("8.0 / 10.0")).toBeInTheDocument();

    const progressBars = screen.getAllByRole("progressbar");
    expect(progressBars.length).toBe(2);
  });

  it("renders dimension strengths, gaps, and rationale summary", () => {
    render(
      <DimensionPerformance
        dimensions={mockComprehensiveReport.dimensional_breakdown}
      />
    );

    expect(
      screen.getByText("Strong accuracy across the board with minor concurrency oversights.")
    ).toBeInTheDocument();
    expect(screen.getByText("Factual alignment with chunking logic")).toBeInTheDocument();
    expect(
      screen.getByText("Overstated ChromaDB thread safety guarantees")
    ).toBeInTheDocument();
  });

  it("returns null when dimensions array is empty", () => {
    const { container } = render(<DimensionPerformance dimensions={[]} />);
    expect(container.firstChild).toBeNull();
  });
});

