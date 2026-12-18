import React from "react";
import {
  CheckCircle2,
  ExternalLink,
  Star,
  GitBranch,
  Layers,
  FileCode2,
  Database,
  ArrowRight,
  Clock,
  AlertTriangle,
} from "lucide-react";
import { RepoMetadata, IngestionResponse } from "@/types/ingestion";
import { IndexResponse, RepositoryStatusResponse } from "@/types/rag";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";
import { Button } from "@/components/common/Button";

export interface RepositoryReadyCardProps {
  repository: RepoMetadata;
  ingestionData?: IngestionResponse | null;
  indexingData?: IndexResponse | null;
  statusData?: RepositoryStatusResponse | null;
  onContinue: () => void;
  onReset: () => void;
}

export const RepositoryReadyCard: React.FC<RepositoryReadyCardProps> = ({
  repository,
  ingestionData,
  indexingData,
  statusData,
  onContinue,
  onReset,
}) => {
  const totalChunks =
    indexingData?.chunks_indexed ??
    statusData?.total_chunks ??
    ingestionData?.chunks_produced ??
    0;

  const languages = statusData?.languages ?? [];
  const warnings = ingestionData?.warnings ?? [];

  const totalDuration =
    (ingestionData?.duration_ms ?? 0) + (indexingData?.duration_ms ?? 0);

  return (
    <Card variant="default" className="border-emerald-500/30 bg-surface-900/40 shadow-xl shadow-black/50">
      <CardHeader className="pb-4 border-b border-border-subtle">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
              <CheckCircle2 className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <CardTitle className="text-base sm:text-lg font-bold text-white">
                  {repository.full_name}
                </CardTitle>
                <Badge variant="success" size="sm" dot>
                  Ready for Interview
                </Badge>
              </div>
              <p className="text-xs text-surface-400 mt-0.5 line-clamp-1">
                {repository.description || "Public GitHub repository indexed and grounded."}
              </p>
            </div>
          </div>

          <a
            href={repository.url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs text-surface-400 hover:text-white transition-colors self-start sm:self-auto"
          >
            <span>View on GitHub</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </CardHeader>

      <CardContent className="pt-5 space-y-6">
        {/* Repo attributes row */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className="flex items-center gap-1 px-2.5 py-1 rounded bg-surface-800 text-surface-300 font-mono text-[11px] border border-border-subtle">
            <GitBranch className="w-3.5 h-3.5 text-primary" />
            <span>{repository.default_branch || "main"}</span>
          </div>
          {repository.stars !== undefined && (
            <div className="flex items-center gap-1 px-2.5 py-1 rounded bg-surface-800 text-surface-300 font-mono text-[11px] border border-border-subtle">
              <Star className="w-3.5 h-3.5 text-amber-400" />
              <span>{repository.stars.toLocaleString()} stars</span>
            </div>
          )}
          {repository.commit_sha && (
            <div className="flex items-center gap-1 px-2.5 py-1 rounded bg-surface-800 text-surface-300 font-mono text-[11px] border border-border-subtle">
              <span className="text-surface-500">commit:</span>
              <span>{repository.commit_sha.slice(0, 7)}</span>
            </div>
          )}
          {totalDuration > 0 && (
            <div className="flex items-center gap-1 px-2.5 py-1 rounded bg-surface-800 text-surface-300 font-mono text-[11px] border border-border-subtle ml-auto">
              <Clock className="w-3.5 h-3.5 text-surface-400" />
              <span>{(totalDuration / 1000).toFixed(2)}s</span>
            </div>
          )}
        </div>

        {/* Indexing Metrics Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="p-3 rounded-lg bg-surface-950/60 border border-border-subtle space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-surface-400">
              <FileCode2 className="w-3.5 h-3.5 text-primary" />
              <span>Files Ingested</span>
            </div>
            <div className="text-xl font-bold font-mono text-white">
              {ingestionData ? ingestionData.files_selected : "—"}
            </div>
            <p className="text-[10px] text-surface-500">
              {ingestionData
                ? `of ${ingestionData.files_discovered} discovered`
                : "Parsed source files"}
            </p>
          </div>

          <div className="p-3 rounded-lg bg-surface-950/60 border border-border-subtle space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-surface-400">
              <Layers className="w-3.5 h-3.5 text-accent" />
              <span>AST Chunks</span>
            </div>
            <div className="text-xl font-bold font-mono text-white">
              {ingestionData ? ingestionData.chunks_produced : totalChunks}
            </div>
            <p className="text-[10px] text-surface-500">Functions, classes & modules</p>
          </div>

          <div className="p-3 rounded-lg bg-surface-950/60 border border-border-subtle space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-surface-400">
              <Database className="w-3.5 h-3.5 text-emerald-400" />
              <span>Vectors Indexed</span>
            </div>
            <div className="text-xl font-bold font-mono text-white">
              {totalChunks}
            </div>
            <p className="text-[10px] text-surface-500">ChromaDB embeddings</p>
          </div>

          <div className="p-3 rounded-lg bg-surface-950/60 border border-border-subtle space-y-1">
            <div className="flex items-center gap-1.5 text-xs text-surface-400">
              <span className="w-2 h-2 rounded-full bg-purple-400" />
              <span>Languages</span>
            </div>
            <div className="text-sm font-semibold font-mono text-surface-200 truncate pt-1">
              {languages.length > 0 ? languages.join(", ") : "Python, TS/JS"}
            </div>
            <p className="text-[10px] text-surface-500">Syntax analyzed</p>
          </div>
        </div>

        {/* Warnings callout if non-fatal warnings occurred */}
        {warnings.length > 0 && (
          <div className="p-3 rounded-lg bg-amber-950/20 border border-amber-500/30 text-xs space-y-1">
            <div className="flex items-center gap-1.5 font-semibold text-amber-300">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span>Ingestion Notice ({warnings.length})</span>
            </div>
            <ul className="list-disc list-inside text-amber-200/80 space-y-0.5 text-[11px] pl-1">
              {warnings.map((w, idx) => (
                <li key={idx} className="truncate">
                  {w}
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Action Buttons */}
        <div className="flex flex-col-reverse sm:flex-row items-center justify-between gap-3 pt-2">
          <Button variant="ghost" size="sm" onClick={onReset} className="w-full sm:w-auto">
            Index Another Repository
          </Button>

          <Button
            size="md"
            onClick={onContinue}
            rightIcon={<ArrowRight className="w-4 h-4" />}
            className="w-full sm:w-auto"
          >
            Configure Technical Interview
          </Button>
        </div>
      </CardContent>
    </Card>
  );
};

