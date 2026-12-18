import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useMutation } from "@tanstack/react-query";
import {
  GitBranch,
  ShieldCheck,
  ArrowRight,
  RefreshCw,
  CheckCircle2,
} from "lucide-react";
import { ingestRepository, indexRepository, getRepositoryStatus } from "@/api/ingestion";
import { IngestionResponse } from "@/types/ingestion";
import { IndexResponse, RepositoryStatusResponse } from "@/types/rag";
import { useSessionStore } from "@/store/sessionStore";
import { RepositoryUrlForm } from "@/components/repository/RepositoryUrlForm";
import { IngestionProgress, IngestionStageState } from "@/components/repository/IngestionProgress";
import { RepositoryReadyCard } from "@/components/repository/RepositoryReadyCard";
import { RepositoryErrorState } from "@/components/repository/RepositoryErrorState";
import { Card, CardContent } from "@/components/common/Card";
import { Button } from "@/components/common/Button";

type SetupStep =
  | "idle"
  | "checking"
  | "already_indexed"
  | "ingesting"
  | "indexing"
  | "ready"
  | "error";

export const RepositorySetupPage: React.FC = () => {
  const navigate = useNavigate();
  const setActiveRepository = useSessionStore((state) => state.setActiveRepository);

  const [step, setStep] = useState<SetupStep>("idle");
  const [targetUrl, setTargetUrl] = useState<string>("");
  const [forceReindexChoice, setForceReindexChoice] = useState<boolean>(false);
  const [existingStatus, setExistingStatus] = useState<RepositoryStatusResponse | null>(null);

  const [ingestionData, setIngestionData] = useState<IngestionResponse | null>(null);
  const [indexingData, setIndexingData] = useState<IndexResponse | null>(null);

  const [failedStep, setFailedStep] = useState<"submission" | "ingestion" | "indexing" | "check">("submission");
  const [currentError, setCurrentError] = useState<unknown>(null);

  // TanStack Query Mutations
  const ingestMutation = useMutation({
    mutationFn: (url: string) => ingestRepository({ repo_url: url }),
  });

  const indexMutation = useMutation({
    mutationFn: (params: { url: string; force: boolean }) =>
      indexRepository({ repo_url: params.url, force_reindex: params.force }),
  });

  // Start the full pipeline
  const executePipeline = async (url: string, force: boolean) => {
    setTargetUrl(url);
    setForceReindexChoice(force);
    setCurrentError(null);

    // 1. If not forcing re-index, check if repository is already indexed
    if (!force) {
      setStep("checking");
      try {
        const statusRes = await getRepositoryStatus({ repo_url: url });
        if (statusRes.is_indexed && statusRes.total_chunks > 0) {
          setExistingStatus(statusRes);
          setStep("already_indexed");
          return;
        }
      } catch {
        // Status check failure is non-fatal; continue to fresh ingestion
      }
    }

    // 2. Perform Code Ingestion
    await runIngestion(url, force);
  };

  const runIngestion = async (url: string, force: boolean) => {
    setStep("ingesting");
    setFailedStep("ingestion");
    setCurrentError(null);

    try {
      const ingestRes = await ingestMutation.mutateAsync(url);
      setIngestionData(ingestRes);

      // 3. Immediately trigger Vector Indexing upon successful ingestion
      await runIndexing(url, force, ingestRes);
    } catch (err) {
      setCurrentError(err);
      setStep("error");
    }
  };

  const runIndexing = async (
    url: string,
    force: boolean,
    completedIngestion?: IngestionResponse | null
  ) => {
    setStep("indexing");
    setFailedStep("indexing");
    setCurrentError(null);

    try {
      const indexRes = await indexMutation.mutateAsync({ url, force });
      setIndexingData(indexRes);

      const activeIngest = completedIngestion ?? ingestionData;
      const repoFullName = activeIngest?.repository.full_name || indexRes.repo_id;

      // Persist ready repository to session store
      setActiveRepository({
        repo_id: indexRes.repo_id,
        repo_url: url,
        full_name: repoFullName,
        default_branch: activeIngest?.repository.default_branch,
        stars: activeIngest?.repository.stars,
        description: activeIngest?.repository.description,
        total_chunks: indexRes.chunks_indexed,
      });

      setStep("ready");
    } catch (err) {
      setCurrentError(err);
      setStep("error");
    }
  };

  const handleUseExistingIndex = () => {
    if (!existingStatus) return;

    setActiveRepository({
      repo_id: existingStatus.repo_id,
      repo_url: targetUrl,
      full_name: existingStatus.repo_id,
      total_chunks: existingStatus.total_chunks,
      languages: existingStatus.languages,
    });

    setStep("ready");
  };

  const handleForceReindex = () => {
    setExistingStatus(null);
    runIngestion(targetUrl, true);
  };

  const handleRetry = () => {
    if (failedStep === "indexing") {
      runIndexing(targetUrl, forceReindexChoice, ingestionData);
    } else {
      runIngestion(targetUrl, forceReindexChoice);
    }
  };

  const handleReset = () => {
    setStep("idle");
    setTargetUrl("");
    setIngestionData(null);
    setIndexingData(null);
    setExistingStatus(null);
    setCurrentError(null);
  };

  const handleContinue = () => {
    navigate("/configure");
  };

  const mapProgressStage = (): IngestionStageState => {
    if (step === "checking" || step === "idle") return "idle";
    if (step === "ingesting") return "ingesting";
    if (step === "indexing") return "indexing";
    if (step === "ready") return "ready";
    if (step === "error") return "error";
    return "idle";
  };

  const isProcessing = step === "checking" || step === "ingesting" || step === "indexing";

  return (
    <div className="max-w-4xl mx-auto py-8 px-4 space-y-8">
      {/* Page Header */}
      <section className="text-center space-y-3">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-surface-900 border border-primary/30 text-xs font-mono text-accent">
          <GitBranch className="w-3.5 h-3.5 text-primary" />
          <span>Codebase Knowledge Base Setup</span>
        </div>
        <h1 className="text-2xl sm:text-4xl font-extrabold text-white tracking-tight">
          Repository Ingestion & Indexing
        </h1>
        <p className="text-sm text-surface-400 max-w-xl mx-auto leading-relaxed">
          Provide any public GitHub repository. GrillMe will download the archive, parse its AST
          structure into syntax chunks, and compute local dense embeddings in ChromaDB for
          evidence-grounded interviewing.
        </p>
      </section>

      {/* Main Workflow Area */}
      <div className="space-y-6">
        {/* URL Submission Form (shown when idle or during initial setup) */}
        {step === "idle" && (
          <RepositoryUrlForm
            initialUrl={targetUrl}
            onSubmit={(canonicalUrl, force) => executePipeline(canonicalUrl, force)}
            isLoading={isProcessing}
          />
        )}

        {/* Existing Repository Detection Alert */}
        {step === "already_indexed" && existingStatus && (
          <Card variant="default" className="border-primary/40 bg-primary/5 shadow-lg shadow-black/40">
            <CardContent className="pt-6 space-y-5">
              <div className="flex items-start gap-3.5">
                <div className="p-2 rounded-lg bg-primary/10 border border-primary/20 text-primary mt-0.5">
                  <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                </div>
                <div className="space-y-1">
                  <h3 className="text-sm font-semibold text-white tracking-tight">
                    Repository Already Indexed
                  </h3>
                  <p className="text-xs text-surface-300 leading-relaxed">
                    <span className="font-mono font-semibold text-white">
                      {existingStatus.repo_id}
                    </span>{" "}
                    is already indexed in ChromaDB with{" "}
                    <span className="font-mono font-semibold text-emerald-400">
                      {existingStatus.total_chunks}
                    </span>{" "}
                    vector chunks across{" "}
                    <span className="font-mono text-surface-200">
                      {existingStatus.languages.join(", ") || "supported languages"}
                    </span>
                    .
                  </p>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row items-center justify-between gap-3 pt-2 border-t border-border-subtle">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleForceReindex}
                  leftIcon={<RefreshCw className="w-3.5 h-3.5" />}
                  className="w-full sm:w-auto"
                >
                  Force Fresh Re-index
                </Button>

                <div className="flex items-center gap-2 w-full sm:w-auto justify-end">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={handleReset}
                    className="w-full sm:w-auto"
                  >
                    Different Repo
                  </Button>
                  <Button
                    size="sm"
                    onClick={handleUseExistingIndex}
                    rightIcon={<ArrowRight className="w-3.5 h-3.5" />}
                    className="w-full sm:w-auto"
                  >
                    Use Existing Index
                  </Button>
                </div>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Progress Pipeline (shown while ingesting, indexing, or in error state) */}
        {(isProcessing || (step === "error" && failedStep !== "submission")) && (
          <IngestionProgress
            stage={mapProgressStage()}
            ingestionData={ingestionData}
            indexingData={indexingData}
            errorMessage={currentError instanceof Error ? currentError.message : undefined}
          />
        )}

        {/* Error State Card */}
        {step === "error" && (
          <RepositoryErrorState
            error={currentError}
            failedStep={failedStep}
            onRetry={handleRetry}
            onReset={handleReset}
          />
        )}

        {/* Ready Success Card */}
        {step === "ready" && (
          <RepositoryReadyCard
            repository={
              ingestionData?.repository || {
                owner: targetUrl.split("/").slice(-2)[0] || "repository",
                name: targetUrl.split("/").slice(-1)[0] || "codebase",
                full_name:
                  ingestionData?.repository.full_name ||
                  existingStatus?.repo_id ||
                  targetUrl.replace(/^https?:\/\/github\.com\//i, ""),
                url: targetUrl,
                default_branch: ingestionData?.repository.default_branch || "main",
                description:
                  ingestionData?.repository.description ||
                  "Vector knowledge base verified and loaded.",
                stars: ingestionData?.repository.stars ?? 0,
                commit_sha: ingestionData?.repository.commit_sha ?? null,
              }
            }
            ingestionData={ingestionData}
            indexingData={indexingData}
            statusData={existingStatus}
            onContinue={handleContinue}
            onReset={handleReset}
          />
        )}
      </div>

      {/* Safety & Sandbox Notice */}
      <section className="p-4 rounded-xl bg-surface-900/30 border border-border-subtle flex items-start gap-3 text-xs text-surface-400">
        <ShieldCheck className="w-4 h-4 text-primary shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-semibold text-surface-200">Zero Code Execution Safety Guarantee</span>
          <p className="leading-relaxed text-surface-400">
            GrillMe never executes user repository scripts, builds, or dependency installers. Code is
            treated strictly as passive text and parsed into abstract syntax trees (ASTs) using isolated
            language grammar engines.
          </p>
        </div>
      </section>
    </div>
  );
};

