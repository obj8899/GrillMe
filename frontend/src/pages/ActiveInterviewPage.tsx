import React, { useState, useEffect, useRef } from "react";
import { useParams, useNavigate, Link } from "react-router-dom";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  CheckCircle2,
  AlertOctagon,
  FileText,
  AlertCircle,
  RotateCcw,
} from "lucide-react";
import { getInterview, submitAnswer, cancelInterview } from "@/api/interview";
import { useSessionStore } from "@/store/sessionStore";
import { InterviewStatusBadge } from "@/components/interview/InterviewStatusBadge";
import { CurrentQuestionCard } from "@/components/interview/CurrentQuestionCard";
import { AnswerComposer } from "@/components/interview/AnswerComposer";
import { InterviewTurnHistory } from "@/components/interview/InterviewTurnHistory";
import { InterviewSidebar } from "@/components/interview/InterviewSidebar";
import { CancelInterviewModal } from "@/components/interview/CancelInterviewModal";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { Skeleton } from "@/components/common/Skeleton";

export const ActiveInterviewPage: React.FC = () => {
  const { interviewId } = useParams<{ interviewId: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { activeRepository, upsertSession } = useSessionStore();

  const [isCancelModalOpen, setIsCancelModalOpen] = useState(false);
  const activeQuestionRef = useRef<HTMLDivElement>(null);

  // 1. Fetch live interview state
  const {
    data: interview,
    isLoading,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ["interview", interviewId],
    queryFn: () => getInterview(interviewId!),
    enabled: Boolean(interviewId),
    refetchInterval: false,
  });

  // Sync state to local session store
  useEffect(() => {
    if (interview) {
      upsertSession({
        interview_id: interview.interview_id,
        repo_id: interview.repo_id,
        status: interview.status,
        created_at: interview.created_at,
        overall_score: interview.overall_score,
        total_turns: interview.max_turns,
      });
    }
  }, [interview, upsertSession]);

  // Scroll to active question whenever current turn advances
  useEffect(() => {
    if (
      interview?.current_turn &&
      activeQuestionRef.current &&
      typeof activeQuestionRef.current.scrollIntoView === "function"
    ) {
      activeQuestionRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [interview?.current_turn]);

  // 2. Submit Answer Mutation
  const submitMutation = useMutation({
    mutationFn: (answer: string) => submitAnswer(interviewId!, answer),
    onSuccess: (updatedInterview) => {
      queryClient.setQueryData(["interview", interviewId], updatedInterview);
    },
  });

  // 3. Cancel Interview Mutation
  const cancelMutation = useMutation({
    mutationFn: () => cancelInterview(interviewId!),
    onSuccess: (updatedInterview) => {
      queryClient.setQueryData(["interview", interviewId], updatedInterview);
      setIsCancelModalOpen(false);
    },
  });

  const isLive =
    interview?.status === "waiting_for_answer" ||
    interview?.status === "in_progress" ||
    interview?.status === "created";

  const isCompleted = interview?.status === "completed";
  const isCancelled = interview?.status === "cancelled";

  // Loading State Skeleton
  if (isLoading) {
    return (
      <div className="max-w-7xl mx-auto py-8 px-4 space-y-6">
        <div className="flex items-center justify-between">
          <Skeleton className="w-48 h-6 rounded" />
          <Skeleton className="w-32 h-6 rounded-full" />
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 space-y-6">
            <Skeleton className="w-full h-48 rounded-xl" />
            <Skeleton className="w-full h-40 rounded-xl" />
          </div>
          <div>
            <Skeleton className="w-full h-72 rounded-xl" />
          </div>
        </div>
      </div>
    );
  }

  // Error State
  if (isError || !interview) {
    const errorMsg =
      error instanceof Error
        ? error.message
        : "Failed to load interview session from the backend.";

    return (
      <div className="max-w-2xl mx-auto py-12 px-4 space-y-6 text-center">
        <Card variant="elevated" className="border-red-500/30 bg-surface-900/60 p-8 space-y-5">
          <div className="w-14 h-14 rounded-full bg-red-500/10 border border-red-500/20 text-red-400 mx-auto flex items-center justify-center">
            <AlertCircle className="w-7 h-7" />
          </div>

          <div className="space-y-2">
            <h2 className="text-xl font-bold text-white">Interview Not Available</h2>
            <p className="text-sm text-surface-400 leading-relaxed max-w-md mx-auto">
              {errorMsg}
            </p>
          </div>

          <div className="flex items-center justify-center gap-3 pt-2">
            <Button variant="secondary" size="md" onClick={() => refetch()} leftIcon={<RotateCcw className="w-4 h-4" />}>
              Retry Connection
            </Button>
            <Button variant="outline" size="md" onClick={() => navigate("/configure")}>
              Return to Configuration
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  // Latest turn to determine if active question is follow-up
  const lastTurn = interview.turns.length > 0 ? interview.turns[interview.turns.length - 1] : null;
  const isFollowUp = Boolean(lastTurn?.is_follow_up);

  return (
    <div className="max-w-7xl mx-auto py-6 px-4 space-y-6 animate-in fade-in duration-200">
      {/* Top Navigation & Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border-subtle">
        <div className="flex items-center gap-3">
          <Link
            to="/configure"
            className="p-1.5 rounded-lg text-surface-400 hover:text-white hover:bg-surface-800 transition-colors"
            title="Return to Configuration"
            aria-label="Return to configuration"
          >
            <ArrowLeft className="w-4 h-4" />
          </Link>

          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold text-white tracking-tight">
                {interview.repo_id}
              </h1>
              <InterviewStatusBadge status={interview.status} size="sm" />
            </div>
            <p className="text-xs text-surface-400">
              Technical Interview Workspace &bull; LangGraph Grounded Engine
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-xs text-right hidden sm:block">
            <span className="text-surface-400">Progression: </span>
            <span className="font-semibold text-white">
              Turn {interview.current_turn} of {interview.max_turns}
            </span>
          </div>

          {isLive && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => setIsCancelModalOpen(true)}
              className="text-red-400 hover:text-red-300 hover:bg-red-500/10 border-red-500/30"
            >
              Cancel Session
            </Button>
          )}

          {isCompleted && (
            <Link to={`/report/${interview.interview_id}`}>
              <Button variant="primary" size="sm" leftIcon={<FileText className="w-3.5 h-3.5" />}>
                View Final Report
              </Button>
            </Link>
          )}
        </div>
      </div>

      {/* Main Workspace Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Main Content: Left Column (2 Cols) */}
        <div className="lg:col-span-2 space-y-6">
          {/* Completed State Banner */}
          {isCompleted && (
            <Card
              variant="elevated"
              className="border-emerald-500/40 bg-gradient-to-r from-emerald-950/40 via-surface-900/60 to-surface-900/60 p-6 space-y-4"
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex items-center gap-3">
                  <div className="p-2.5 rounded-full bg-emerald-500/10 border border-emerald-500/25 text-emerald-400 shrink-0">
                    <CheckCircle2 className="w-6 h-6" />
                  </div>
                  <div>
                    <h2 className="text-lg font-bold text-white tracking-tight">
                      Interview Completed!
                    </h2>
                    <p className="text-xs text-surface-300 mt-0.5">
                      All interview turns have been successfully conducted and grounded against your codebase.
                    </p>
                  </div>
                </div>

                {interview.overall_score !== null && interview.overall_score !== undefined && (
                  <div className="text-right shrink-0">
                    <span className="text-[11px] text-surface-400 uppercase tracking-wider block">Overall Score</span>
                    <span className="text-2xl font-extrabold text-emerald-400 font-mono">
                      {interview.overall_score.toFixed(1)} <span className="text-sm font-normal text-surface-400">/ 10</span>
                    </span>
                  </div>
                )}
              </div>

              <div className="pt-2 flex items-center justify-between border-t border-emerald-500/20">
                <span className="text-xs text-surface-400">
                  Ready to inspect code explanations, factual verifications, and practice retry questions.
                </span>
                <Link to={`/report/${interview.interview_id}`}>
                  <Button variant="primary" size="md" leftIcon={<FileText className="w-4 h-4" />}>
                    Open Performance Report
                  </Button>
                </Link>
              </div>
            </Card>
          )}

          {/* Cancelled State Banner */}
          {isCancelled && (
            <Card
              variant="elevated"
              className="border-red-500/30 bg-surface-900/60 p-5 flex items-start gap-3.5"
            >
              <div className="p-2 rounded-full bg-red-500/10 border border-red-500/25 text-red-400 shrink-0">
                <AlertOctagon className="w-5 h-5" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-white">Interview Cancelled</h3>
                <p className="text-xs text-surface-400 leading-relaxed">
                  This interview was cancelled before completion. Past responses and evaluations up to Turn {interview.current_turn} have been preserved below.
                </p>
              </div>
            </Card>
          )}

          {/* Active Question & Answer Composer Section */}
          {isLive && interview.current_question && (
            <div ref={activeQuestionRef} className="space-y-5">
              <CurrentQuestionCard
                question={interview.current_question}
                turnIndex={interview.current_turn}
                maxTurns={interview.max_turns}
                topic={interview.current_topic}
                isFollowUp={isFollowUp}
                isLoading={submitMutation.isPending}
              />

              <AnswerComposer
                onSubmit={async (ans) => {
                  await submitMutation.mutateAsync(ans);
                }}
                isSubmitting={submitMutation.isPending}
                disabled={!isLive || submitMutation.isPending}
                error={submitMutation.error instanceof Error ? submitMutation.error.message : null}
              />
            </div>
          )}

          {/* Completed Turns History */}
          <InterviewTurnHistory turns={interview.turns} />
        </div>

        {/* Sidebar: Right Column (1 Col) */}
        <div>
          <InterviewSidebar
            interview={interview}
            repository={activeRepository}
            onCancelClick={() => setIsCancelModalOpen(true)}
            className="sticky top-6"
          />
        </div>
      </div>

      {/* Cancel Confirmation Modal */}
      <CancelInterviewModal
        isOpen={isCancelModalOpen}
        onClose={() => setIsCancelModalOpen(false)}
        onConfirm={() => cancelMutation.mutate()}
        isCancelling={cancelMutation.isPending}
      />
    </div>
  );
};
