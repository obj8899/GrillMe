import { apiClient } from "./client";
import { ComprehensiveReport } from "@/types/report";

/**
 * Fetch finalized performance report in structured JSON format.
 */
export async function getReportJson(
  interviewId: string
): Promise<ComprehensiveReport> {
  const response = await apiClient.get<ComprehensiveReport>(
    `/api/interviews/${encodeURIComponent(interviewId)}/report`,
    {
      params: { format: "json" },
    }
  );
  return response.data;
}

/**
 * Fetch finalized performance report formatted in GitHub Flavored Markdown.
 */
export async function getReportMarkdown(
  interviewId: string
): Promise<string> {
  const response = await apiClient.get<string>(
    `/api/interviews/${encodeURIComponent(interviewId)}/report`,
    {
      params: { format: "markdown" },
      responseType: "text",
    }
  );
  return response.data;
}

