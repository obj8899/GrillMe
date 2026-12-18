import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { Badge } from "../Badge";

describe("Badge component", () => {
  it("renders text label correctly", () => {
    render(<Badge>Verified</Badge>);
    expect(screen.getByText("Verified")).toBeInTheDocument();
  });

  it("applies success and danger variant styles", () => {
    const { rerender } = render(<Badge variant="success">Pass</Badge>);
    expect(screen.getByText("Pass").parentElement).toHaveClass("bg-emerald-500/10");

    rerender(<Badge variant="danger">Fail</Badge>);
    expect(screen.getByText("Fail").parentElement).toHaveClass("bg-red-500/10");
  });

  it("renders dot indicator when dot prop is enabled", () => {
    const { container } = render(<Badge dot>Active</Badge>);
    const dot = container.querySelector(".rounded-full.shrink-0");
    expect(dot).toBeInTheDocument();
  });
});

