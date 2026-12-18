import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { RepositoryUrlForm } from "../RepositoryUrlForm";

describe("RepositoryUrlForm component", () => {
  it("renders input, sample buttons, and submit button", () => {
    render(
      <RepositoryUrlForm
        onSubmit={vi.fn()}
        isLoading={false}
      />
    );

    expect(screen.getByLabelText(/GitHub Repository URL/i)).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Analyze & Index Repository/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/octocat\/hello-world/i)).toBeInTheDocument();
  });

  it("shows validation error on invalid input blur", () => {
    render(
      <RepositoryUrlForm
        onSubmit={vi.fn()}
        isLoading={false}
      />
    );

    const input = screen.getByLabelText(/GitHub Repository URL/i);
    fireEvent.change(input, { target: { value: "invalid-url" } });
    fireEvent.blur(input);

    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(screen.getByText(/URL must be a public GitHub repository/i)).toBeInTheDocument();
  });

  it("populates input when a sample repo is clicked", () => {
    render(
      <RepositoryUrlForm
        onSubmit={vi.fn()}
        isLoading={false}
      />
    );

    const sampleBtn = screen.getByRole("button", { name: "pallets/flask" });
    fireEvent.click(sampleBtn);

    const input = screen.getByLabelText(/GitHub Repository URL/i) as HTMLInputElement;
    expect(input.value).toBe("https://github.com/pallets/flask");
  });

  it("submits canonical URL and forceReindex state", () => {
    const handleSubmit = vi.fn();
    render(
      <RepositoryUrlForm
        onSubmit={handleSubmit}
        isLoading={false}
      />
    );

    const input = screen.getByLabelText(/GitHub Repository URL/i);
    fireEvent.change(input, { target: { value: "https://github.com/tiangolo/fastapi.git" } });

    const checkbox = screen.getByLabelText(/Force re-index/i);
    fireEvent.click(checkbox);

    const submitBtn = screen.getByRole("button", { name: /Analyze & Index Repository/i });
    fireEvent.click(submitBtn);

    expect(handleSubmit).toHaveBeenCalledTimes(1);
    expect(handleSubmit).toHaveBeenCalledWith(
      "https://github.com/tiangolo/fastapi",
      true
    );
  });

  it("disables submit button when loading", () => {
    render(
      <RepositoryUrlForm
        initialUrl="https://github.com/tiangolo/fastapi"
        onSubmit={vi.fn()}
        isLoading={true}
      />
    );

    const submitBtn = screen.getByRole("button", { name: /Analyzing Repository.../i });
    expect(submitBtn).toBeDisabled();
  });
});

