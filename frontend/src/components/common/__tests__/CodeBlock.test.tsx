import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { CodeBlock } from "../CodeBlock";

describe("CodeBlock component", () => {
  it("renders code content and language badge", () => {
    const code = "const message: string = 'hello';";
    render(<CodeBlock code={code} language="typescript" />);

    expect(screen.getByText("typescript")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /copy code/i })).toBeInTheDocument();
  });

  it("copies code to clipboard on button click", async () => {
    const writeTextMock = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: writeTextMock,
      },
      configurable: true,
      writable: true,
    });

    render(<CodeBlock code="def solve(): pass" language="python" filePath="app/solution.py" />);

    expect(screen.getByText("app/solution.py")).toBeInTheDocument();

    const copyBtn = screen.getByRole("button", { name: /copy code/i });
    fireEvent.click(copyBtn);

    await waitFor(() => {
      expect(writeTextMock).toHaveBeenCalledWith("def solve(): pass");
      expect(screen.getByText("Copied")).toBeInTheDocument();
    });
  });
});
