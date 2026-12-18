import React, { useState } from "react";
import { clsx } from "clsx";
import { Link } from "react-router-dom";
import {
  GitBranch,
  ExternalLink,
  Copy,
  Check,
  ShieldCheck,
  FileText,
  Database,
  StopCircle,
} from "lucide-react";
import { InterviewResponse } from "@/types/interview";
import { ReadyRepository } from "@/store/sessionStore";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";
import { Button } from "@/components/common/Button";
import { InterviewStatusBadge } from "./InterviewStatusBadge";

export interface InterviewSidebarProps {
  interview: InterviewResponse;
  repository?: ReadyRepository | null;
  onCancelClick: () => void;
  className?: string;
}

export const InterviewSidebar: React.FC<InterviewSidebarProps> = ({
  interview,
  repository,
  onCancelClick,
  className,
}) => {
  const [copiedId, setCopiedId] = useState(false);

  const handleCopyId = async () => {
    try {
      await navigator.clipboard.writeText(interview.interview_id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 2000);
    } catch {
      // Fallback
    }
  };

  const isLive =
    interview.status === "waiting_for_answer" ||
    interview.status === "in_progress" ||
    interview.status === "created";

  const repoFullName = repository?.full_name || interview.repo_id;
  const repoUrl =
    repository?.repo_url ||
    (interview.repo_id ? `https://github.com/${interview.repo_id}` : undefined);

  return (
    <div className={clsx("space-y-4", className)} aria-label="Interview Session Metadata">
      {/* Session Overview Card */}
      <Card variant="default" className="bg-surface-900/60 border-border-default">
        <CardHeader className="py-3 px-4 flex items-center justify-between">
          <CardTitle className="text-xs uppercase tracking-wider text-surface-400 font-semibold">
            Session Status
          </CardTitle>
          <InterviewStatusBadge status={interview.status} size="sm" />
        </CardHeader>

        <CardContent className="p-4 space-y-3.5 text-xs">
          {/* Interview ID */}
          <div className="space-y-1">
            <span className="text-surface-400 font-medium">Session ID</span>
            <div className="flex items-center justify-between p-2 rounded bg-surface-950 border border-border-subtle font-mono text-[11px] text-surface-300">
              <span className="truncate max-w-[170px]" title={interview.interview_id}>
                {interview.interview_id}
              </span>
              <button
                type="button"
                onClick={handleCopyId}
                className="p-1 rounded text-surface-400 hover:text-white transition-colors"
                title="Copy Session ID"
                aria-label={copiedId ? "Session ID copied" : "Copy session ID"}
              >
                {copiedId ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
              </button>
            </div>
          </div>

          {/* Turn Progress */}
          <div className="space-y-1">
            <div className="flex justify-between text-surface-400">
              <span>Turn Progress</span>
              <span className="font-semibold text-white">
                {interview.current_turn} of {interview.max_turns}
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-surface-800 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-primary to-accent transition-all duration-300"
                style={{
                  width: `${Math.min(
                    100,
                    Math.round((interview.current_turn / Math.max(1, interview.max_turns)) * 100)
                  )}%`,
                }}
              />
            </div>
          </div>

          {/* Auto-save checkpoint indicator */}
          <div className="pt-2 border-t border-border-subtle/60 flex items-center gap-2 text-[11px] text-surface-400">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span>SQLite state checkpoint active</span>
          </div>
        </CardContent>
      </Card>

      {/* Repository Context Card */}
      <Card variant="default" className="bg-surface-900/60 border-border-default">
        <CardHeader className="py-3 px-4">
          <CardTitle className="text-xs uppercase tracking-wider text-surface-400 font-semibold flex items-center gap-1.5">
            <GitBranch className="w-3.5 h-3.5 text-primary" />
            <span>Target Repository</span>
          </CardTitle>
        </CardHeader>

        <CardContent className="p-4 space-y-3 text-xs">
          <div>
            <span className="text-surface-400 text-[11px] block mb-0.5">Repository</span>
            <div className="flex items-center justify-between font-mono font-medium text-white break-all">
              <span>{repoFullName}</span>
              {repoUrl && (
                <a
                  href={repoUrl}
                  target="_blank"
                  rel="noreferrer noopener"
                  className="p-1 rounded text-surface-400 hover:text-accent ml-2 shrink-0"
                  title="Open GitHub repository"
                  aria-label="Open repository on GitHub"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                </a>
              )}
            </div>
          </div>

          {repository?.total_chunks !== undefined && (
            <div className="flex items-center justify-between text-surface-400 pt-2 border-t border-border-subtle/50">
              <span className="flex items-center gap-1">
                <Database className="w-3 h-3 text-primary" />
                <span>RAG Chunks</span>
              </span>
              <span className="font-mono text-surface-200">
                {repository.total_chunks.toLocaleString()}
              </span>
            </div>
          )}

          {repository?.languages && repository.languages.length > 0 && (
            <div className="space-y-1.5 pt-2 border-t border-border-subtle/50">
              <span className="text-surface-400 text-[11px]">Languages</span>
              <div className="flex flex-wrap gap-1">
                {repository.languages.map((lang) => (
                  <Badge key={lang} variant="default" size="sm">
                    {lang}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Session Actions Card */}
      <div className="pt-1 space-y-2">
        {interview.status === "completed" && (
          <Link to={`/report/${interview.interview_id}`} className="block">
            <Button variant="primary" size="md" className="w-full" leftIcon={<FileText className="w-4 h-4" />}>
              View Performance Report
            </Button>
          </Link>
        )}

        {isLive && (
          <Button
            variant="ghost"
            size="sm"
            onClick={onCancelClick}
            className="w-full text-red-400 hover:text-red-300 hover:bg-red-500/10 border border-red-500/20"
            leftIcon={<StopCircle className="w-4 h-4" />}
          >
            End Interview Session
          </Button>
        )}
      </div>
    </div>
  );
};
