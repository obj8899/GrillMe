import React, { useState } from "react";
import { Link } from "react-router-dom";
import {
  GitBranch,
  Copy,
  Check,
  Calendar,
  Layers,
  ArrowLeft,
  ExternalLink,
  ShieldCheck,
  Award,
} from "lucide-react";
import { ComprehensiveReport } from "@/types/report";
import { Badge } from "@/components/common/Badge";
import { ReportExportButton } from "./ReportExportButton";

export interface ReportHeaderProps {
  report: ComprehensiveReport;
  className?: string;
}

export const ReportHeader: React.FC<ReportHeaderProps> = ({ report, className }) => {
  const [copiedId, setCopiedId] = useState(false);

  const handleCopyId = async () => {
    try {
      await navigator.clipboard.writeText(report.interview_id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 2000);
    } catch {
      // Fallback
    }
  };

  const formattedDate = (() => {
    try {
      return new Date(report.completed_at).toLocaleDateString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return report.completed_at;
    }
  })();

  const githubUrl = `https://github.com/${report.repo_id}`;

  return (
    <div className={`space-y-4 pb-6 border-b border-border-default ${className || ""}`}>
      {/* Top action row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to="/history"
          className="text-xs text-surface-400 hover:text-white transition-colors inline-flex items-center gap-1.5"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span>Back to Session History</span>
        </Link>

        <div className="flex items-center gap-2.5">
          <Badge variant="success" size="md" dot>
            <ShieldCheck className="w-3.5 h-3.5 mr-1 text-emerald-400" />
            Evaluation Finalized
          </Badge>

          <ReportExportButton
            interviewId={report.interview_id}
            repoId={report.repo_id}
          />
        </div>
      </div>

      {/* Main title & metadata row */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
              <Award className="w-6 h-6 text-primary" />
              <span>Technical Performance Report</span>
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-surface-400">
            {/* Repository */}
            <div className="flex items-center gap-1.5 font-mono text-surface-200">
              <GitBranch className="w-3.5 h-3.5 text-primary" />
              <a
                href={githubUrl}
                target="_blank"
                rel="noreferrer noopener"
                className="hover:text-accent hover:underline inline-flex items-center gap-1"
                title="View on GitHub"
              >
                <span>{report.repo_id}</span>
                <ExternalLink className="w-3 h-3 text-surface-400" />
              </a>
            </div>

            {/* Session ID */}
            <div className="flex items-center gap-1">
              <span className="text-surface-500 font-mono">ID:</span>
              <span className="font-mono text-surface-300">{report.interview_id}</span>
              <button
                type="button"
                onClick={handleCopyId}
                aria-label={copiedId ? "ID Copied" : "Copy interview ID"}
                className="p-0.5 rounded text-surface-400 hover:text-white transition-colors"
                title="Copy Session ID"
              >
                {copiedId ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
              </button>
            </div>

            {/* Candidate */}
            {report.candidate_id && (
              <div className="flex items-center gap-1">
                <span className="text-surface-500">Candidate:</span>
                <span className="text-surface-300 font-medium">{report.candidate_id}</span>
              </div>
            )}

            {/* Date */}
            <div className="flex items-center gap-1 text-surface-400">
              <Calendar className="w-3.5 h-3.5 text-surface-500" />
              <span>{formattedDate}</span>
            </div>

            {/* Total turns */}
            <div className="flex items-center gap-1 text-surface-400">
              <Layers className="w-3.5 h-3.5 text-surface-500" />
              <span>{report.total_turns} turns evaluated</span>
              {(report.primary_questions_count !== undefined || report.difficulty) && (
                <span className="text-surface-500">
                  · {[
                    report.interview_type ? `${report.interview_type}` : null,
                    report.difficulty ? `${report.difficulty}` : null,
                    report.primary_questions_count !== undefined
                      ? `${report.primary_questions_count} primary / ${report.follow_up_questions_count ?? 0} follow-up`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

