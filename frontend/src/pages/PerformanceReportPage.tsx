import React, { useEffect } from "react";
import { useParams, Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  AlertCircle,
  RotateCcw,
  Clock,
  FileQuestion,
} from "lucide-react";
import { getReportJson } from "@/api/report";
import { useSessionStore } from "@/store/sessionStore";
import { ReportHeader } from "@/components/report/ReportHeader";
import { OverallScoreCard } from "@/components/report/OverallScoreCard";
import { DimensionPerformance } from "@/components/report/DimensionPerformance";
import { TopicAnalysis } from "@/components/report/TopicAnalysis";
import { EvidenceHighlights } from "@/components/report/EvidenceHighlights";
import { DiscrepanciesSection } from "@/components/report/DiscrepanciesSection";
import { TurnScorecards } from "@/components/report/TurnScorecards";
import { RecommendationsSection } from "@/components/report/RecommendationsSection";
import { PracticeQuestions } from "@/components/report/PracticeQuestions";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { Skeleton } from "@/components/common/Skeleton";

export const PerformanceReportPage: React.FC = () => {
  const { interviewId } = useParams<{ interviewId: string }>();
  const upsertSession = useSessionStore((state) => state.upsertSession);

  const {
    data: report,
    isLoading,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ["report", interviewId],
    queryFn: () => getReportJson(interviewId!),
    enabled: Boolean(interviewId),
  });

  // Sync finalized score to session store when report is loaded
  useEffect(() => {
    if (report) {
      upsertSession({
        interview_id: report.interview_id,
        repo_id: report.repo_id,
        candidate_id: report.candidate_id,
        created_at: report.created_at,
        status: "completed",
        overall_score: report.overall_score,
        performance_band: report.performance_band,
        total_turns: report.total_turns,
      });
    }
  }, [report, upsertSession]);

  // Loading skeleton
  if (isLoading) {
    return (
      <div className="max-w-7xl mx-auto py-8 px-4 space-y-8 animate-in fade-in duration-200">
        <div className="space-y-4">
          <Skeleton className="w-40 h-5 rounded" />
          <Skeleton className="w-80 h-9 rounded" />
          <Skeleton className="w-96 h-4 rounded" />
        </div>
        <Skeleton className="w-full h-56 rounded-2xl" />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Skeleton className="w-full h-72 rounded-xl" />
          <Skeleton className="w-full h-72 rounded-xl" />
        </div>
      </div>
    );
  }

  // Error States (409 Conflict = not completed, 404 = missing, 500 = server error)
  if (isError || !report) {
    const errorMsg =
      error instanceof Error ? error.message : "Failed to load report from server.";
    const isConflict =
      errorMsg.includes("409") ||
      errorMsg.toLowerCase().includes("not available") ||
      errorMsg.toLowerCase().includes("not completed");
    const isNotFound = errorMsg.includes("404") || errorMsg.toLowerCase().includes("not found");

    if (isConflict) {
      return (
        <div className="max-w-2xl mx-auto py-16 px-4 text-center">
          <Card variant="elevated" className="border-amber-500/30 bg-surface-900/60 p-8 space-y-5">
            <div className="w-14 h-14 rounded-full bg-amber-500/10 border border-amber-500/25 text-amber-400 mx-auto flex items-center justify-center">
              <Clock className="w-7 h-7" />
            </div>
            <div className="space-y-2">
              <h2 className="text-xl font-bold text-white tracking-tight">
                Interview In Progress
              </h2>
              <p className="text-sm text-surface-400 leading-relaxed max-w-md mx-auto">
                The comprehensive performance report is synthesized only after all interview turns are completed and finalized.
              </p>
            </div>
            <div className="flex items-center justify-center gap-3 pt-2">
              <Link to={`/interview/${interviewId}`}>
                <Button variant="primary" size="md">
                  Return to Active Interview
                </Button>
              </Link>
              <Link to="/history">
                <Button variant="outline" size="md">
                  View History
                </Button>
              </Link>
            </div>
          </Card>
        </div>
      );
    }

    if (isNotFound) {
      return (
        <div className="max-w-2xl mx-auto py-16 px-4 text-center">
          <Card variant="elevated" className="border-red-500/30 bg-surface-900/60 p-8 space-y-5">
            <div className="w-14 h-14 rounded-full bg-red-500/10 border border-red-500/25 text-red-400 mx-auto flex items-center justify-center">
              <FileQuestion className="w-7 h-7" />
            </div>
            <div className="space-y-2">
              <h2 className="text-xl font-bold text-white tracking-tight">
                Report Not Found
              </h2>
              <p className="text-sm text-surface-400 leading-relaxed max-w-md mx-auto">
                No interview session or report matches the identifier &ldquo;{interviewId}&rdquo;.
              </p>
            </div>
            <div className="flex items-center justify-center gap-3 pt-2">
              <Link to="/history">
                <Button variant="secondary" size="md">
                  Browse Session History
                </Button>
              </Link>
              <Link to="/setup">
                <Button variant="outline" size="md">
                  Setup New Repository
                </Button>
              </Link>
            </div>
          </Card>
        </div>
      );
    }

    // General network / server error
    return (
      <div className="max-w-2xl mx-auto py-16 px-4 text-center">
        <Card variant="elevated" className="border-red-500/30 bg-surface-900/60 p-8 space-y-5">
          <div className="w-14 h-14 rounded-full bg-red-500/10 border border-red-500/25 text-red-400 mx-auto flex items-center justify-center">
            <AlertCircle className="w-7 h-7" />
          </div>
          <div className="space-y-2">
            <h2 className="text-xl font-bold text-white tracking-tight">
              Report Retrieval Failed
            </h2>
            <p className="text-sm text-surface-400 leading-relaxed max-w-md mx-auto">
              {errorMsg}
            </p>
          </div>
          <div className="flex items-center justify-center gap-3 pt-2">
            <Button
              variant="secondary"
              size="md"
              onClick={() => refetch()}
              leftIcon={<RotateCcw className="w-4 h-4" />}
            >
              Retry Connection
            </Button>
            <Link to="/history">
              <Button variant="outline" size="md">
                Return to History
              </Button>
            </Link>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto py-8 px-4 space-y-8 animate-in fade-in duration-200">
      {/* Report Header & Metadata */}
      <ReportHeader report={report} />

      {/* Executive Summary & Overall Score Card */}
      <OverallScoreCard report={report} />

      {/* Rubric Dimensional Breakdown */}
      <DimensionPerformance dimensions={report.dimensional_breakdown} />

      {/* Architectural Component & Topic Analysis */}
      <TopicAnalysis
        topics={report.topic_breakdowns}
        strongTopics={report.strong_topics}
        weakTopics={report.weak_topics}
      />

      {/* Interview Blueprint Coverage Summary (Phase 8E) */}
      {report.coverage_analysis && report.coverage_analysis.stages.length > 0 && (
        <section className="rounded-xl border border-border-default bg-surface-900/60 shadow-lg p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border-subtle pb-3">
            <h2 className="text-base font-semibold text-white">Interview Coverage Summary</h2>
            <span className="text-xs text-surface-400">
              {report.coverage_analysis.explored_concepts_count} of{" "}
              {report.coverage_analysis.total_planned_concepts} planned concepts explored
            </span>
          </div>
          {report.coverage_analysis.coverage_note && (
            <p className="text-xs text-surface-300">{report.coverage_analysis.coverage_note}</p>
          )}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3">
            {report.coverage_analysis.stages.map((st) => (
              <div
                key={st.stage_id}
                className="p-3 rounded-lg bg-surface-950/70 border border-border-subtle space-y-1 text-xs"
              >
                <div className="font-semibold text-white">{st.stage_name}</div>
                <div className="text-surface-400">
                  {st.explored_concepts} / {st.total_planned_concepts} explored ·{" "}
                  {st.untested_concepts} untested
                </div>
                <div className="text-[11px] text-accent capitalize">
                  {st.coverage_status.replace(/_/g, " ")}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Ground-Truth Evidence Highlights */}
      <EvidenceHighlights highlights={report.evidence_highlights} />

      {/* Discrepancies and Code Contradictions */}
      <DiscrepanciesSection
        discrepancies={report.discrepancy_explanations}
        claimReviews={report.claim_reviews}
      />

      {/* Chronological Turn Scorecards */}
      <TurnScorecards scorecards={report.turn_scorecards} />

      {/* Actionable Recommendations */}
      <RecommendationsSection
        recommendations={report.actionable_recommendations}
        roadmap={report.revision_roadmap}
      />

      {/* Targeted Practice Questions */}
      <PracticeQuestions questions={report.retry_questions} />
    </div>
  );
};
