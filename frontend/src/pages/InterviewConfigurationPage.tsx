import React, { useState } from "react";
import { useNavigate, Link } from "react-router-dom";
import { GitBranch, AlertCircle, ArrowLeft, PlusCircle, CheckCircle2 } from "lucide-react";
import { useSessionStore } from "@/store/sessionStore";
import { createInterview } from "@/api/interview";
import { CreateInterviewRequest } from "@/types/interview";
import { InterviewConfigForm } from "@/components/interview/InterviewConfigForm";
import { Card } from "@/components/common/Card";
import { Button } from "@/components/common/Button";

export const InterviewConfigurationPage: React.FC = () => {
  const navigate = useNavigate();
  const { activeRepository, setActiveInterviewId, upsertSession } = useSessionStore();
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submissionError, setSubmissionError] = useState<string | null>(null);

  const handleStartInterview = async (config: CreateInterviewRequest) => {
    setIsSubmitting(true);
    setSubmissionError(null);

    try {
      const interview = await createInterview(config);

      // Record in session store
      setActiveInterviewId(interview.interview_id);
      upsertSession({
        interview_id: interview.interview_id,
        repo_id: interview.repo_id,
        candidate_id: config.candidate_id,
        created_at: interview.created_at,
        status: interview.status,
        interview_type: config.interview_type,
        difficulty: config.difficulty,
        total_turns: config.max_turns,
      });

      // Navigate to live interview workspace
      navigate(`/interview/${interview.interview_id}`);
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Failed to initialize interview session. Please check backend connectivity.";
      setSubmissionError(message);
      setIsSubmitting(false);
    }
  };

  // If no repository is active, show the setup prompt
  if (!activeRepository) {
    return (
      <div className="max-w-3xl mx-auto py-10 px-4 space-y-6 animate-in fade-in duration-200">
        <div className="flex items-center gap-2">
          <Link
            to="/setup"
            className="text-xs text-surface-400 hover:text-white transition-colors flex items-center gap-1"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back to Repository Setup</span>
          </Link>
        </div>

        <Card variant="elevated" className="border-border-default bg-surface-900/60 p-8 text-center space-y-6">
          <div className="w-16 h-16 rounded-full bg-primary/10 border border-primary/25 text-accent mx-auto flex items-center justify-center">
            <GitBranch className="w-8 h-8" />
          </div>

          <div className="max-w-md mx-auto space-y-2">
            <h2 className="text-xl font-bold text-white tracking-tight">
              Repository Setup Required
            </h2>
            <p className="text-sm text-surface-400 leading-relaxed">
              GrillMe grounds technical interview questions and fact-checks answers directly against your actual codebase.
              Please submit and index a GitHub repository first before starting an interview.
            </p>
          </div>

          <div className="pt-2">
            <Link to="/setup">
              <Button variant="primary" size="lg" leftIcon={<PlusCircle className="w-4 h-4" />}>
                Setup & Index Repository
              </Button>
            </Link>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto py-8 px-4 space-y-8 animate-in fade-in duration-200">
      {/* Breadcrumb navigation */}
      <div className="flex items-center justify-between">
        <Link
          to="/setup"
          className="text-xs text-surface-400 hover:text-white transition-colors flex items-center gap-1.5"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span>Switch Target Repository</span>
        </Link>

        <span className="text-xs text-emerald-400 flex items-center gap-1 bg-emerald-500/10 px-2.5 py-1 rounded-full border border-emerald-500/20">
          <CheckCircle2 className="w-3.5 h-3.5" />
          <span>Ready for Interview</span>
        </span>
      </div>

      {submissionError && (
        <div
          role="alert"
          className="p-4 rounded-xl bg-red-500/10 border border-red-500/25 text-red-300 text-sm flex items-start gap-3"
        >
          <AlertCircle className="w-5 h-5 text-red-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-white">Interview Initialization Failed</h4>
            <p className="text-xs leading-relaxed text-red-300/90">{submissionError}</p>
          </div>
        </div>
      )}

      {/* Main Configuration Form */}
      <InterviewConfigForm
        repository={activeRepository}
        onSubmit={handleStartInterview}
        isSubmitting={isSubmitting}
      />
    </div>
  );
};
