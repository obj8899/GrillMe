import React from "react";
import { Link } from "react-router-dom";
import {
  History,
  Calendar,
  Award,
  ArrowRight,
  Trash2,
  PlusCircle,
  Info,
  Copy,
  Check,
} from "lucide-react";
import { useSessionStore } from "@/store/sessionStore";
import { InterviewStatusBadge } from "@/components/interview/InterviewStatusBadge";
import { Card, CardContent } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { Badge } from "@/components/common/Badge";

export const InterviewHistoryPage: React.FC = () => {
  const { recentSessions, removeSession, clearAllSessions } = useSessionStore();
  const [copiedId, setCopiedId] = React.useState<string | null>(null);

  const handleCopyId = async (id: string, e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    try {
      await navigator.clipboard.writeText(id);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 2000);
    } catch {
      // Fallback
    }
  };

  const formatDate = (isoString: string) => {
    try {
      return new Date(isoString).toLocaleDateString(undefined, {
        month: "short",
        day: "numeric",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return isoString;
    }
  };

  return (
    <div className="max-w-6xl mx-auto py-8 px-4 space-y-8 animate-in fade-in duration-200">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-6 border-b border-border-default">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <History className="w-6 h-6 text-primary" />
            <h1 className="text-2xl font-bold tracking-tight text-white">
              Interview Session History
            </h1>
          </div>
          <p className="text-xs text-surface-400">
            Review past mock interview sessions, resume in-progress interviews, and inspect completed reports.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          {recentSessions.length > 0 && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                if (
                  window.confirm(
                    "Are you sure you want to clear your local session history? This will only clear local browser records."
                  )
                ) {
                  clearAllSessions();
                }
              }}
              className="text-surface-400 hover:text-red-400 hover:border-red-500/30"
              leftIcon={<Trash2 className="w-3.5 h-3.5" />}
            >
              Clear Local History
            </Button>
          )}

          <Link to="/setup">
            <Button variant="primary" size="sm" leftIcon={<PlusCircle className="w-4 h-4" />}>
              New Interview
            </Button>
          </Link>
        </div>
      </div>

      {/* Browser Local Storage Disclosure Banner */}
      <div className="p-3.5 rounded-xl bg-surface-900/60 border border-border-subtle/80 flex items-start gap-3 text-xs text-surface-400">
        <Info className="w-4 h-4 text-primary shrink-0 mt-0.5" />
        <div className="leading-relaxed">
          <strong className="text-surface-300">Browser-Local Storage: </strong>
          Interview sessions are stored locally in this browser&apos;s storage. They are not tied to a remote user account. Clearing browser cookies or site data will remove these local shortcuts.
        </div>
      </div>

      {/* Empty State */}
      {recentSessions.length === 0 ? (
        <Card variant="elevated" className="border-border-default bg-surface-900/50 p-12 text-center space-y-6">
          <div className="w-16 h-16 rounded-full bg-primary/10 border border-primary/20 text-primary mx-auto flex items-center justify-center">
            <History className="w-8 h-8 opacity-80" />
          </div>

          <div className="max-w-md mx-auto space-y-2">
            <h3 className="text-lg font-bold text-white tracking-tight">
              No Local Sessions Found
            </h3>
            <p className="text-xs text-surface-400 leading-relaxed">
              You haven&apos;t conducted any technical interviews in this browser yet. Submit a GitHub repository to get started with an evidence-grounded mock interview.
            </p>
          </div>

          <div className="pt-2">
            <Link to="/setup">
              <Button variant="primary" size="md" leftIcon={<PlusCircle className="w-4 h-4" />}>
                Setup & Index Repository
              </Button>
            </Link>
          </div>
        </Card>
      ) : (
        /* Sessions List */
        <div className="space-y-4">
          {recentSessions.map((session) => {
            const isCompleted = session.status === "completed";
            const targetUrl = isCompleted
              ? `/report/${session.interview_id}`
              : `/interview/${session.interview_id}`;

            return (
              <Card
                key={session.interview_id}
                variant="default"
                className="border-border-default bg-surface-900/60 hover:border-surface-600 transition-all shadow-md group"
              >
                <CardContent className="p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
                  {/* Left info column */}
                  <div className="space-y-2 flex-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <span className="font-bold text-white text-base font-mono truncate">
                        {session.repo_id}
                      </span>
                      <InterviewStatusBadge status={session.status} size="sm" />

                      {session.interview_type && (
                        <Badge variant="default" size="sm">
                          {session.interview_type.replace(/_/g, " ")}
                        </Badge>
                      )}

                      {session.difficulty && (
                        <Badge variant="outline" size="sm">
                          {session.difficulty}
                        </Badge>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-surface-400">
                      {/* Session ID */}
                      <div className="flex items-center gap-1 font-mono">
                        <span className="text-surface-500">ID:</span>
                        <span className="text-surface-300">{session.interview_id}</span>
                        <button
                          type="button"
                          onClick={(e) => handleCopyId(session.interview_id, e)}
                          className="p-0.5 text-surface-400 hover:text-white transition-colors"
                          title="Copy Session ID"
                          aria-label={copiedId === session.interview_id ? "Copied ID" : "Copy session ID"}
                        >
                          {copiedId === session.interview_id ? (
                            <Check className="w-3 h-3 text-emerald-400" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                        </button>
                      </div>

                      {/* Date */}
                      <div className="flex items-center gap-1">
                        <Calendar className="w-3.5 h-3.5 text-surface-500" />
                        <span>{formatDate(session.created_at)}</span>
                      </div>

                      {/* Candidate */}
                      {session.candidate_id && (
                        <div className="text-surface-300">
                          Candidate: {session.candidate_id}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right actions & score column */}
                  <div className="flex items-center gap-3 shrink-0 self-end sm:self-center">
                    {session.overall_score !== null && session.overall_score !== undefined && (
                      <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-surface-950 border border-border-subtle font-mono text-sm">
                        <Award className="w-4 h-4 text-primary" />
                        <span className="font-bold text-white">
                          {session.overall_score.toFixed(1)}
                        </span>
                        <span className="text-surface-500 text-xs">/ 10</span>
                      </div>
                    )}

                    <Link to={targetUrl}>
                      <Button
                        variant={isCompleted ? "primary" : "secondary"}
                        size="sm"
                        rightIcon={<ArrowRight className="w-3.5 h-3.5" />}
                      >
                        {isCompleted ? "View Report" : "Continue"}
                      </Button>
                    </Link>

                    <button
                      type="button"
                      onClick={() => removeSession(session.interview_id)}
                      className="p-2 rounded-lg text-surface-500 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                      title="Remove from history list"
                      aria-label="Remove session from history list"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
};
