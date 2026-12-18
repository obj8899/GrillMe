import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { DimensionPerformance } from "../DimensionPerformance";
import { TurnScorecards } from "../TurnScorecards";
import { DiscrepanciesSection } from "../DiscrepanciesSection";
import { PracticeQuestions } from "../PracticeQuestions";
import { PerformanceReportPage } from "@/pages/PerformanceReportPage";
import { mockComprehensiveReport } from "@/test/fixtures/reportFixture";
import * as reportApi from "@/api/report";
import { ComprehensiveReport } from "@/types/report";

vi.mock("@/api/report", () => ({
  getReportJson: vi.fn(),
  getReportMarkdown: vi.fn(),
}));

describe("Phase 8E Personalized Report UI Features", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders 'Not Applicable' badge cleanly without progressbar when applicable is false", () => {
    render(
      <DimensionPerformance
        dimensions={[
          {
            dimension_name: "edge_case_awareness",
            average_score: 3.0,
            ten_scale_score: 0.0,
            applicable: false,
            assessed_turns: 0,
            top_strengths: [],
            common_gaps: [],
            rationale_summary: "Outside asked questions' scope.",
          },
        ]}
      />
    );

    expect(screen.getByText("Not Applicable")).toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).toBeNull();
  });

  it("expands full untruncated candidate answer and renders grounded answer outline", () => {
    const longAnswer = "A".repeat(360) + " TAIL_END_MARKER";
    render(
      <TurnScorecards
        scorecards={[
          {
            turn_index: 0,
            question_id: "P1",
            topic: "Ingestion",
            question: "How are batches validated?",
            candidate_answer_excerpt: "A".repeat(300) + "...",
            full_candidate_answer: longAnswer,
            overall_score: 8.2,
            correctness: true,
            is_follow_up: false,
            applicable_dimensions: ["technical_accuracy", "implementation_depth"],
            key_strengths: ["Cited Pydantic model"],
            key_gaps: [],
            recommended_improvement: "Mention field validator limits.",
            suggested_answer_outline: {
              core_point: "Batches validate strictly via Pydantic before DB writes.",
              supporting_repository_evidence: ["`app/api/ingest.py` (lines 1-20)"],
              technical_explanation: "Schemas reject malformed batches prior to UPSERT.",
              illustrative_example_answer: "Illustrative example: Pydantic validates payloads.",
              evidence_sufficient_for_example: true,
            },
          },
        ]}
      />
    );

    expect(screen.getByText("P1")).toBeInTheDocument();
    expect(screen.queryByText(/TAIL_END_MARKER/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Show Full Response/i }));
    expect(screen.getByText(/TAIL_END_MARKER/)).toBeInTheDocument();
    expect(screen.getByText("Suggested Answer Outline")).toBeInTheDocument();
    expect(screen.getByText(/Illustrative Example Answer:/i)).toBeInTheDocument();
  });

  it("renders resolved contradiction badge, epistemic claim reviews, and extension drill badge", () => {
    render(
      <div>
        <DiscrepanciesSection
          discrepancies={[
            {
              topic: "Storage",
              candidate_assertion: "Uses Redis",
              codebase_reality: "Uses PostgreSQL",
              citation: { file_path: "app/db.py", start_line: 10 },
              severity: "moderate",
              conceptual_explanation: "Persistence layer uses SQL.",
              remediation_advice: "Review app/db.py.",
              is_resolved: true,
              resolution_note: "Clarified accurately in follow-up Turn #2.",
            },
          ]}
          claimReviews={[
            {
              claim_id: "c1",
              turn_number: 1,
              topic: "Storage",
              statement: "Writes rows to PostgreSQL",
              category: "implementation",
              evidence_basis: "verified_implementation",
              verdict: "supported",
              explanation: "Verified SQL insert.",
              evidence_references: ["`app/db.py` (lines 10-20)"],
              is_retracted_or_resolved: false,
            },
          ]}
        />
        <PracticeQuestions
          questions={[
            {
              question_id: "retry_1",
              topic: "Storage",
              target_weakness: "Extension beyond initial scope",
              prompt: "Analyze lock contention under 10x write load.",
              difficulty: "senior",
              hint: "Check pool limits in app/db.py.",
              code_reference_file: "app/db.py",
              is_extension_question: true,
              reason_for_retry: "Probes failure boundaries.",
            },
          ]}
        />
      </div>
    );

    expect(screen.getByText("Resolved in Follow-up")).toBeInTheDocument();
    expect(screen.getByText(/Clarified accurately in follow-up Turn #2/i)).toBeInTheDocument();
    expect(screen.getByText(/Epistemic Claim Verification Summary/i)).toBeInTheDocument();
    expect(screen.getByText("Extension Drill")).toBeInTheDocument();
  });

  it("renders coverage summary and prioritized revision roadmap on PerformanceReportPage", async () => {
    const richReport: ComprehensiveReport = {
      ...mockComprehensiveReport,
      report_version: "8e.1",
      primary_questions_count: 3,
      follow_up_questions_count: 0,
      coverage_analysis: {
        stages: [
          {
            stage_id: "stage_1_project_understanding",
            stage_name: "Stage 1 — Project Understanding",
            total_planned_concepts: 2,
            explored_concepts: 1,
            understood_concepts: 1,
            partial_or_clarification_concepts: 0,
            untested_concepts: 1,
            coverage_status: "partially_covered",
            explored_concept_names: ["Purpose"],
            untested_concept_names: ["Users"],
          },
        ],
        total_planned_concepts: 2,
        explored_concepts_count: 1,
        untested_concepts_count: 1,
        untested_concepts: ["Users (Stage 1 — Project Understanding)"],
        session_completion_summary: "Completed 3 primary question(s).",
        coverage_note: "Explored 1 of 2 planned concepts; untested concepts are not weaknesses.",
      },
      revision_roadmap: [
        {
          priority: 1,
          topic_or_concept: "Concurrency",
          why_it_matters: "Needs checkpointer verification.",
          target_files_or_modules: ["backend/app/interview/checkpointer.py"],
          what_to_review_and_practice: "Inspect locking around sqlite3 connections.",
          verification_goal: "Explain SqliteSaver lock semantics cleanly.",
        },
      ],
    };
    vi.mocked(reportApi.getReportJson).mockResolvedValue(richReport);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/report/int_8e_page"]}>
          <Routes>
            <Route path="/report/:interviewId" element={<PerformanceReportPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("Interview Coverage Summary")).toBeInTheDocument();
    });
    expect(screen.getByText("Prioritized Revision Plan")).toBeInTheDocument();
    expect(screen.getByText("Priority 1")).toBeInTheDocument();
  });
});
