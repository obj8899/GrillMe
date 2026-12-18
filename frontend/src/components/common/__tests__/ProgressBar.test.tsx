import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { ProgressBar } from "../ProgressBar";

describe("ProgressBar component", () => {
  it("renders with correct ARIA attributes", () => {
    render(<ProgressBar value={60} max={100} label="Ingestion Progress" showValue />);

    const progressbar = screen.getByRole("progressbar");
    expect(progressbar).toHaveAttribute("aria-valuenow", "60");
    expect(progressbar).toHaveAttribute("aria-valuemin", "0");
    expect(progressbar).toHaveAttribute("aria-valuemax", "100");
    expect(screen.getByText("Ingestion Progress")).toBeInTheDocument();
    expect(screen.getByText("60%")).toBeInTheDocument();
  });

  it("clamps values exceeding max to 100%", () => {
    render(<ProgressBar value={150} max={100} showValue />);
    expect(screen.getByText("100%")).toBeInTheDocument();
  });
});

