import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { DiscrepanciesSection } from "../DiscrepanciesSection";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("DiscrepanciesSection", () => {
  it("renders contradicted assertions with claim vs codebase reality comparison", () => {
    render(
      <DiscrepanciesSection
        discrepancies={mockComprehensiveReport.discrepancy_explanations}
      />
    );

    expect(
      screen.getByText("Codebase Discrepancies & Contradictions")
    ).toBeInTheDocument();
    expect(screen.getByText("Moderate Discrepancy")).toBeInTheDocument();
    expect(
      screen.getByText(/The checkpointer uses an in-memory queue to serialize writes/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/The checkpointer uses threading.Lock around sqlite3 connections/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Inspect SQLiteCheckpointerManager in backend\/app\/interview\/checkpointer.py/i)
    ).toBeInTheDocument();
  });

  it("renders positive zero-contradictions notice when discrepancies list is empty", () => {
    render(<DiscrepanciesSection discrepancies={[]} />);

    expect(
      screen.getByText(/Zero Factual Contradictions/i)
    ).toBeInTheDocument();
  });
});

