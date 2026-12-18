import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { EvidenceHighlights } from "../EvidenceHighlights";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("EvidenceHighlights", () => {
  it("renders claim quote, verdict badge, code citation, and explanation", () => {
    render(
      <EvidenceHighlights
        highlights={mockComprehensiveReport.evidence_highlights}
      />
    );

    expect(
      screen.getByText("Repository Grounding & Evidence Highlights")
    ).toBeInTheDocument();
    expect(screen.getByText("Verified Ground Truth")).toBeInTheDocument();
    expect(
      screen.getByText(/The ingestion module parses files without executing repository code/i)
    ).toBeInTheDocument();
    expect(
      screen.getAllByText("backend/app/ingestion/parsers/python_parser.py")[0]
    ).toBeInTheDocument();
    expect(screen.getByText(":L25–40")).toBeInTheDocument();
    expect(
      screen.getByText(/Corroborated by static AST parsing implementation/i)
    ).toBeInTheDocument();
  });

  it("returns null when highlights list is empty", () => {
    const { container } = render(<EvidenceHighlights highlights={[]} />);
    expect(container.firstChild).toBeNull();
  });
});
