import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { CurrentQuestionCard } from "../CurrentQuestionCard";

describe("CurrentQuestionCard", () => {
  it("renders question text, turn index, and topic badge", () => {
    render(
      <CurrentQuestionCard
        question="How does your data ingestion pipeline handle duplicate entries?"
        turnIndex={2}
        maxTurns={5}
        topic="data_flow"
      />
    );

    expect(screen.getByText(/Question 2 of 5/i)).toBeInTheDocument();
    expect(screen.getByText(/data flow/i)).toBeInTheDocument();
    expect(
      screen.getByText("How does your data ingestion pipeline handle duplicate entries?")
    ).toBeInTheDocument();
  });

  it("renders adaptive follow-up badge when isFollowUp is true", () => {
    render(
      <CurrentQuestionCard
        question="Could you clarify how your fallback logic recovers from network timeouts?"
        turnIndex={3}
        maxTurns={5}
        isFollowUp={true}
      />
    );

    expect(screen.getByText("Adaptive Follow-up")).toBeInTheDocument();
  });

  it("shows loading state when isLoading is true", () => {
    render(
      <CurrentQuestionCard
        question="Some question"
        turnIndex={1}
        maxTurns={5}
        isLoading={true}
      />
    );

    expect(
      screen.getByText(/Formulating technical question from repository context/i)
    ).toBeInTheDocument();
  });

  it("renders null when question is null", () => {
    const { container } = render(
      <CurrentQuestionCard question={null} turnIndex={1} maxTurns={5} />
    );
    expect(container.firstChild).toBeNull();
  });
});
