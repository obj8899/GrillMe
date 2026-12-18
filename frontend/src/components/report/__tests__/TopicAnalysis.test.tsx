import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { TopicAnalysis } from "../TopicAnalysis";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";

describe("TopicAnalysis", () => {
  it("renders topic cards with scores, status badges, and tested questions", () => {
    render(
      <TopicAnalysis
        topics={mockComprehensiveReport.topic_breakdowns}
        strongTopics={mockComprehensiveReport.strong_topics}
        weakTopics={mockComprehensiveReport.weak_topics}
      />
    );

    expect(
      screen.getByText("Architectural Component & Topic Analysis")
    ).toBeInTheDocument();
    expect(screen.getByText("System Design")).toBeInTheDocument();
    expect(screen.getByText("Proficient")).toBeInTheDocument();
    expect(screen.getByText("8.5")).toBeInTheDocument();

    expect(screen.getByText("Concurrency")).toBeInTheDocument();
    expect(screen.getByText("Needs Review")).toBeInTheDocument();
    expect(screen.getByText("6.5")).toBeInTheDocument();

    expect(
      screen.getByText(/Explain the architectural boundaries between ingestion and RAG/i)
    ).toBeInTheDocument();
  });

  it("returns null when topics list is empty", () => {
    const { container } = render(<TopicAnalysis topics={[]} />);
    expect(container.firstChild).toBeNull();
  });
});

