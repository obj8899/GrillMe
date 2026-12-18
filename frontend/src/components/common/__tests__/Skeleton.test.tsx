import { describe, it, expect } from "vitest";
import { render } from "@testing-library/react";
import { Skeleton } from "../Skeleton";

describe("Skeleton component", () => {
  it("renders with shimmer animation base class and aria-hidden", () => {
    const { container } = render(<Skeleton width="100px" height="20px" />);
    const el = container.firstChild as HTMLElement;
    expect(el).toHaveClass("animate-pulse");
    expect(el).toHaveAttribute("aria-hidden", "true");
    expect(el).toHaveStyle({ width: "100px", height: "20px" });
  });

  it("applies circular variant class", () => {
    const { container } = render(<Skeleton variant="circular" width={40} height={40} />);
    expect(container.firstChild).toHaveClass("rounded-full");
  });
});

