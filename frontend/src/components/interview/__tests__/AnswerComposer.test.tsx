import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { AnswerComposer } from "../AnswerComposer";

describe("AnswerComposer", () => {
  it("renders textarea, character counter, and submit button", () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<AnswerComposer onSubmit={onSubmit} isSubmitting={false} />);

    expect(
      screen.getByLabelText(/Your Technical Response/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/0 \/ 20,000 characters/i)).toBeInTheDocument();

    const submitBtn = screen.getByRole("button", { name: /Submit Answer/i });
    expect(submitBtn).toBeDisabled();
  });

  it("enables submit and calls onSubmit with trimmed answer", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<AnswerComposer onSubmit={onSubmit} isSubmitting={false} />);

    const textarea = screen.getByRole("textbox", {
      name: /Your technical response to the current question/i,
    });
    fireEvent.change(textarea, {
      target: { value: "We implemented a custom thread pool for task isolation." },
    });

    const submitBtn = screen.getByRole("button", { name: /Submit Answer/i });
    expect(submitBtn).not.toBeDisabled();

    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith(
        "We implemented a custom thread pool for task isolation."
      );
    });

    // Successfully submitted: input should be cleared
    expect(textarea).toHaveValue("");
  });

  it("submits on Ctrl+Enter keyboard shortcut", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<AnswerComposer onSubmit={onSubmit} isSubmitting={false} />);

    const textarea = screen.getByRole("textbox", {
      name: /Your technical response to the current question/i,
    });
    fireEvent.change(textarea, { target: { value: "Testing Ctrl+Enter trigger" } });

    fireEvent.keyDown(textarea, { key: "Enter", ctrlKey: true });

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith("Testing Ctrl+Enter trigger");
    });
  });

  it("preserves draft text and displays error when submission fails", async () => {
    const onSubmit = vi.fn().mockRejectedValue(new Error("Network timeout"));
    render(<AnswerComposer onSubmit={onSubmit} isSubmitting={false} />);

    const textarea = screen.getByRole("textbox", {
      name: /Your technical response to the current question/i,
    });
    fireEvent.change(textarea, { target: { value: "Valuable draft answer" } });

    const submitBtn = screen.getByRole("button", { name: /Submit Answer/i });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });

    expect(screen.getByText(/Network timeout/i)).toBeInTheDocument();
    // Draft text MUST be preserved!
    expect(textarea).toHaveValue("Valuable draft answer");
  });
});
