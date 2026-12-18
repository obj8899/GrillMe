import React from "react";
import { CheckCircle2, Loader2, AlertCircle, Circle, FileCode2, Database, ShieldCheck } from "lucide-react";
import { IngestionResponse } from "@/types/ingestion";
import { IndexResponse } from "@/types/rag";
import { Card, CardContent } from "@/components/common/Card";
import { ProgressBar } from "@/components/common/ProgressBar";

export type IngestionStageState = "idle" | "submitting" | "ingesting" | "indexing" | "ready" | "error";

export interface IngestionProgressProps {
  stage: IngestionStageState;
  ingestionData?: IngestionResponse | null;
  indexingData?: IndexResponse | null;
  errorMessage?: string | null;
}

export const IngestionProgress: React.FC<IngestionProgressProps> = ({
  stage,
  ingestionData,
  indexingData,
  errorMessage,
}) => {
  const isSubmissionDone = Boolean(ingestionData) || stage === "indexing" || stage === "ready";
  const isFailedAtSubmission = stage === "error" && !ingestionData;

  const isIngestionDone = isSubmissionDone && Boolean(ingestionData);
  const isIndexingActive = stage === "indexing";
  const isIndexingDone = stage === "ready" || Boolean(indexingData);
  const isFailedAtIndexing = stage === "error" && Boolean(ingestionData) && !indexingData;
  const isReady = stage === "ready";

  const steps = [
    {
      id: "submission",
      title: "Repository Submission & Verification",
      description: isSubmissionDone
        ? "Repository URL verified and archive requested safely."
        : isFailedAtSubmission
        ? errorMessage || "Repository verification or archive request failed."
        : stage === "ingesting" || stage === "submitting"
        ? "Validating GitHub repository accessibility and requesting archive..."
        : "Validating GitHub repository accessibility...",
      status: isSubmissionDone
        ? "complete"
        : isFailedAtSubmission
        ? "error"
        : stage === "ingesting" || stage === "submitting"
        ? "active"
        : "pending",
      icon: ShieldCheck,
    },
    {
      id: "ingestion",
      title: "Syntax-Aware Code Ingestion",
      description: isIngestionDone && ingestionData
        ? `Parsed ${ingestionData.chunks_produced} code chunks from ${ingestionData.files_selected} selected files (${ingestionData.duration_ms ?? 0}ms)`
        : stage === "ingesting"
        ? "Extracting archive, filtering non-code files, and parsing Python & JS/TS AST chunks..."
        : "Pending completion of repository download...",
      status: isIngestionDone
        ? "complete"
        : "pending",
      icon: FileCode2,
    },
    {
      id: "indexing",
      title: "ChromaDB Vector Indexing",
      description: isIndexingDone && indexingData
        ? `Vectorized and stored ${indexingData.chunks_indexed} chunks in ChromaDB (${indexingData.duration_ms ?? 0}ms)`
        : isFailedAtIndexing
        ? errorMessage || "Vector embedding generation or storage failed."
        : isIndexingActive
        ? "Computing dense embeddings and persisting indexed records to vector store..."
        : "Pending completion of AST code chunking...",
      status: isFailedAtIndexing
        ? "error"
        : isIndexingDone
        ? "complete"
        : isIndexingActive
        ? "active"
        : "pending",
      icon: Database,
    },
    {
      id: "ready",
      title: "Repository Readiness",
      description: isReady
        ? "Knowledge base is indexed and ready for grounded technical interview orchestration."
        : "Awaiting final index reconciliation...",
      status: isReady ? "complete" : "pending",
      icon: CheckCircle2,
    },
  ];

  return (
    <Card variant="default" className="border-border-default shadow-lg shadow-black/40">
      <CardContent className="pt-6 space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-white tracking-tight">
              Ingestion & Indexing Pipeline
            </h3>
            <p className="text-xs text-surface-400">
              Live progression based on real backend pipeline operations.
            </p>
          </div>
          {stage !== "ready" && stage !== "error" && (
            <div className="flex items-center gap-2 text-xs font-mono text-primary bg-primary/10 border border-primary/20 px-2.5 py-1 rounded-full">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              <span>
                {stage === "ingesting" ? "Parsing AST Chunks" : "Generating Embeddings"}
              </span>
            </div>
          )}
        </div>

        {/* Indeterminate truthful loading indicator during active work */}
        {(stage === "submitting" || stage === "ingesting" || stage === "indexing") && (
          <div className="space-y-1.5">
            <ProgressBar
              indeterminate
              label={
                stage === "ingesting"
                  ? "Ingestion in progress: Downloading archive & parsing AST code chunks..."
                  : "Indexing in progress: Computing dense embeddings & storing in ChromaDB..."
              }
              size="sm"
            />
          </div>
        )}

        {/* Stage Timeline */}
        <div className="space-y-4 pt-1">
          {steps.map((step, idx) => {
            const isCurrent = step.status === "active";
            const isFinished = step.status === "complete";
            const isError = step.status === "error";

            return (
              <div
                key={step.id}
                className={`relative flex items-start gap-3.5 p-3 rounded-lg border transition-all ${
                  isCurrent
                    ? "bg-surface-800/60 border-primary/40 shadow-sm"
                    : isFinished
                    ? "bg-surface-900/40 border-border-subtle"
                    : isError
                    ? "bg-red-950/20 border-red-500/40"
                    : "bg-surface-950/30 border-transparent opacity-50"
                }`}
              >
                <div className="mt-0.5 shrink-0">
                  {isFinished ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  ) : isCurrent ? (
                    <Loader2 className="w-4 h-4 text-primary animate-spin" />
                  ) : isError ? (
                    <AlertCircle className="w-4 h-4 text-red-400" />
                  ) : (
                    <Circle className="w-4 h-4 text-surface-600" />
                  )}
                </div>

                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className={`text-xs font-semibold ${
                        isCurrent
                          ? "text-primary-300"
                          : isFinished
                          ? "text-surface-100"
                          : isError
                          ? "text-red-300"
                          : "text-surface-500"
                      }`}
                    >
                      {idx + 1}. {step.title}
                    </span>
                  </div>
                  <p
                    className={`text-xs mt-0.5 leading-relaxed ${
                      isError
                        ? "text-red-400"
                        : isCurrent
                        ? "text-surface-300"
                        : "text-surface-400"
                    }`}
                  >
                    {step.description}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
};

