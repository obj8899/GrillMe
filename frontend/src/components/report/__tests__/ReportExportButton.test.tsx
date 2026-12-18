import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { ReportExportButton } from "../ReportExportButton";
import * as reportApi from "@/api/report";

vi.mock("@/api/report", () => ({
  getReportMarkdown: vi.fn(),
  getReportJson: vi.fn(),
}));

describe("ReportExportButton", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders export button and triggers markdown download on click", async () => {
    const mockMarkdown = "# Test Report\n\nOverall Score: 8.5";
    vi.mocked(reportApi.getReportMarkdown).mockResolvedValue(mockMarkdown);

    // Mock URL.createObjectURL and URL.revokeObjectURL
    const createObjectURLMock = vi.fn().mockReturnValue("blob:mock-url");
    const revokeObjectURLMock = vi.fn();
    globalThis.URL.createObjectURL = createObjectURLMock;
    globalThis.URL.revokeObjectURL = revokeObjectURLMock;

    render(
      <ReportExportButton
        interviewId="int_123456"
        repoId="octocat/hello-world"
      />
    );

    const button = screen.getByRole("button", { name: /Export Markdown/i });
    expect(button).toBeInTheDocument();

    fireEvent.click(button);

    await waitFor(() => {
      expect(reportApi.getReportMarkdown).toHaveBeenCalledWith("int_123456");
    });

    expect(createObjectURLMock).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLMock).toHaveBeenCalledTimes(1);
  });

  it("displays error alert when export fails", async () => {
    vi.mocked(reportApi.getReportMarkdown).mockRejectedValue(
      new Error("Network error during markdown export")
    );

    render(
      <ReportExportButton
        interviewId="int_fail_123"
        repoId="octocat/hello-world"
      />
    );

    const button = screen.getByRole("button", { name: /Export Markdown/i });
    fireEvent.click(button);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });

    expect(
      screen.getByText(/Network error during markdown export/i)
    ).toBeInTheDocument();
  });
});

