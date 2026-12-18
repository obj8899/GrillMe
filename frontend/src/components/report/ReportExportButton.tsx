import React, { useState } from "react";
import { Download, Loader2, Check, AlertCircle } from "lucide-react";
import { getReportMarkdown } from "@/api/report";
import { Button } from "@/components/common/Button";

export interface ReportExportButtonProps {
  interviewId: string;
  repoId?: string;
  className?: string;
}

export const ReportExportButton: React.FC<ReportExportButtonProps> = ({
  interviewId,
  repoId,
  className,
}) => {
  const [isExporting, setIsExporting] = useState(false);
  const [exported, setExported] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleExport = async () => {
    if (isExporting) return;
    setIsExporting(true);
    setError(null);

    try {
      const markdownContent = await getReportMarkdown(interviewId);

      // Create blob and trigger browser download
      const blob = new Blob([markdownContent], {
        type: "text/markdown;charset=utf-8;",
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");

      // Generate sanitized filename: grillme-report-[owner-repo]-[id].md
      const cleanRepo = (repoId || "repo")
        .replace(/[/\\?%*:|"<>]/g, "-")
        .toLowerCase();
      link.href = url;
      link.download = `grillme-report-${cleanRepo}-${interviewId.slice(0, 10)}.md`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);

      // Cleanup object URL
      URL.revokeObjectURL(url);

      setExported(true);
      setTimeout(() => setExported(false), 3000);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Failed to download Markdown report. Please try again.";
      setError(msg);
    } finally {
      setIsExporting(false);
    }
  };

  return (
    <div className="relative inline-flex flex-col items-end">
      <Button
        variant="secondary"
        size="sm"
        onClick={handleExport}
        disabled={isExporting}
        className={className}
        leftIcon={
          isExporting ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-primary" />
          ) : exported ? (
            <Check className="w-3.5 h-3.5 text-emerald-400" />
          ) : (
            <Download className="w-3.5 h-3.5 text-surface-300" />
          )
        }
      >
        {isExporting ? "Exporting..." : exported ? "Downloaded!" : "Export Markdown"}
      </Button>

      {error && (
        <div
          role="alert"
          className="absolute top-full mt-2 right-0 z-20 w-72 p-2.5 rounded-lg bg-red-950/90 border border-red-500/40 text-red-300 text-xs shadow-xl flex items-start gap-2"
        >
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
          <div className="leading-snug">{error}</div>
        </div>
      )}
    </div>
  );
};

