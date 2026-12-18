import React from "react";
import { AlertCircle, RefreshCw, ArrowLeft, WifiOff, FileX2, ShieldAlert } from "lucide-react";
import { ApiError } from "@/api/client";
import { Card, CardContent } from "@/components/common/Card";
import { Button } from "@/components/common/Button";

export interface RepositoryErrorStateProps {
  error: unknown;
  failedStep: "submission" | "ingestion" | "indexing" | "check";
  onRetry?: () => void;
  onReset: () => void;
}

export const RepositoryErrorState: React.FC<RepositoryErrorStateProps> = ({
  error,
  failedStep,
  onRetry,
  onReset,
}) => {
  let title = "Operation Failed";
  let message = "An unexpected error occurred while processing the repository.";
  let hint: string | null = null;
  let Icon = AlertCircle;

  if (error instanceof ApiError) {
    message = error.detail || error.message;

    if (error.isNetworkError) {
      title = "Backend Unreachable";
      message =
        "Unable to reach the GrillMe backend server at http://127.0.0.1:8000. Please verify the backend service is running.";
      hint = "Ensure 'uvicorn backend.app.main:app' is active in your terminal.";
      Icon = WifiOff;
    } else if (error.isNotFound) {
      title = "Repository Not Found";
      message =
        "The requested repository does not exist on GitHub, or is private. GrillMe currently supports public repositories only.";
      hint = "Check the spelling of the repository owner and name in the URL.";
      Icon = FileX2;
    } else if (error.status === 413) {
      title = "Repository Size Limit Exceeded";
      message =
        "The repository exceeds safety size limits (maximum 50 MB archive or 500 selected code files).";
      hint = "Try targeting a smaller repository or specialized microservice.";
      Icon = ShieldAlert;
    } else if (error.status === 422) {
      title = "No Supported Code Files";
      message =
        "The repository appears to be empty or contains no supported Python, TypeScript, or JavaScript source files.";
      hint = "Make sure the repository contains readable source code files (.py, .ts, .js, .tsx, .jsx).";
      Icon = FileX2;
    } else if (error.status === 502) {
      title = "GitHub API Rate Limit / Access Issue";
      message =
        "GitHub API rate limits were encountered while downloading the archive. Please wait a moment.";
      hint = "Public unauthenticated GitHub requests are subject to IP rate limits.";
    } else if (failedStep === "indexing") {
      title = "RAG Indexing Failed";
      message =
        error.detail || "Failed to generate vector embeddings or persist records to ChromaDB.";
      hint = "You can retry indexing the already downloaded and parsed repository chunks.";
    } else if (failedStep === "ingestion") {
      title = "Code Ingestion Failed";
    }
  } else if (error instanceof Error) {
    message = error.message;
  }

  const stepLabel =
    failedStep === "indexing"
      ? "vector indexing"
      : failedStep === "ingestion"
      ? "code parsing"
      : "repository setup";

  return (
    <Card variant="default" className="border-red-500/30 bg-red-950/10 shadow-lg shadow-black/40">
      <CardContent className="pt-6 space-y-5">
        <div className="flex items-start gap-3.5">
          <div className="p-2 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 mt-0.5 shrink-0">
            <Icon className="w-5 h-5" />
          </div>
          <div className="space-y-1.5 flex-1 min-w-0">
            <h3 className="text-sm font-semibold text-red-300 tracking-tight">
              {title}
            </h3>
            <p className="text-xs text-red-200/90 leading-relaxed break-words">
              {message}
            </p>
            {hint && (
              <p className="text-[11px] text-surface-400 leading-relaxed bg-surface-950/40 p-2 rounded border border-border-subtle mt-2">
                <span className="font-semibold text-surface-300">Tip:</span> {hint}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-border-subtle">
          <Button
            variant="ghost"
            size="sm"
            onClick={onReset}
            leftIcon={<ArrowLeft className="w-3.5 h-3.5" />}
          >
            Change Repository
          </Button>

          {onRetry && (
            <Button
              variant="secondary"
              size="sm"
              onClick={onRetry}
              leftIcon={<RefreshCw className="w-3.5 h-3.5" />}
            >
              Retry {stepLabel}
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  );
};

