import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { CancelInterviewModal } from "../CancelInterviewModal";

describe("CancelInterviewModal", () => {
  it("renders warning dialog when isOpen is true", () => {
    render(
      <CancelInterviewModal
        isOpen={true}
        onClose={vi.fn()}
        onConfirm={vi.fn()}
      />
    );

    expect(screen.getByText("End Interview Session?")).toBeInTheDocument();
    expect(
      screen.getByText(/Are you sure you want to end this interview session/i)
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Keep Interviewing/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /End Interview/i })
    ).toBeInTheDocument();
  });

  it("calls onClose when Keep Interviewing is clicked", () => {
    const onClose = vi.fn();
    render(
      <CancelInterviewModal
        isOpen={true}
        onClose={onClose}
        onConfirm={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /Keep Interviewing/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("calls onConfirm when End Interview is clicked", () => {
    const onConfirm = vi.fn();
    render(
      <CancelInterviewModal
        isOpen={true}
        onClose={vi.fn()}
        onConfirm={onConfirm}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /End Interview/i }));
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("renders null when isOpen is false", () => {
    const { container } = render(
      <CancelInterviewModal
        isOpen={false}
        onClose={vi.fn()}
        onConfirm={vi.fn()}
      />
    );
    expect(container.firstChild).toBeNull();
  });
});
