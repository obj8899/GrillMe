import React from "react";
import { FileCode, CheckCircle2, AlertOctagon, HelpCircle, BookOpen } from "lucide-react";
import { EvidenceHighlight, ClaimVerdict } from "@/types/report";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";
import { CodeBlock } from "@/components/common/CodeBlock";

export interface EvidenceHighlightsProps {
  highlights: EvidenceHighlight[];
  className?: string;
}

export const EvidenceHighlights: React.FC<EvidenceHighlightsProps> = ({
  highlights,
  className,
}) => {
  if (!highlights || highlights.length === 0) {
    return null;
  }

  const getVerdictBadge = (verdict: ClaimVerdict) => {
    const v = String(verdict || "").toLowerCase();
    if (v.includes("corroborated") || v === "supported") {
      return {
        variant: "success" as const,
        label: "Verified Ground Truth",
        icon: CheckCircle2,
      };
    }
    if (v === "contradicted") {
      return {
        variant: "danger" as const,
        label: "Contradicts Codebase",
        icon: AlertOctagon,
      };
    }
    if (v.includes("unverified")) {
      return {
        variant: "warning" as const,
        label: "Unverified / Gaps in Evidence",
        icon: HelpCircle,
      };
    }
    return {
      variant: "default" as const,
      label: "General Technical Concept",
      icon: BookOpen,
    };
  };

  return (
    <Card variant="default" className={`border-border-default bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex items-center justify-between">
        <div className="flex items-center gap-2">
          <FileCode className="w-4 h-4 text-primary" />
          <CardTitle className="text-base font-semibold text-white">
            Repository Grounding & Evidence Highlights
          </CardTitle>
        </div>
        <span className="text-xs text-surface-400">
          {highlights.length} {highlights.length === 1 ? "claim corroborated" : "claims corroborated"}
        </span>
      </CardHeader>

      <CardContent className="p-6 space-y-5">
        {highlights.map((item, idx) => {
          const badge = getVerdictBadge(item.verdict);
          const Icon = badge.icon;

          return (
            <div
              key={idx}
              className="p-5 rounded-xl bg-surface-950/70 border border-border-subtle space-y-3.5 hover:border-surface-600 transition-colors"
            >
              {/* Claim & Verdict Header */}
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5">
                <Badge variant={badge.variant} size="sm" dot>
                  <Icon className="w-3 h-3 mr-1" />
                  {badge.label}
                </Badge>

                <div className="font-mono text-xs text-surface-400 flex items-center gap-1.5">
                  <span className="text-accent font-semibold">{item.file_path}</span>
                  {item.start_line && (
                    <span className="text-surface-500">
                      :L{item.start_line}
                      {item.end_line ? `–${item.end_line}` : ""}
                    </span>
                  )}
                  {item.symbol_name && (
                    <span className="text-surface-400">({item.symbol_name})</span>
                  )}
                </div>
              </div>

              {/* Candidate Claim Statement */}
              <div className="space-y-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-surface-400">
                  Candidate Claim
                </span>
                <blockquote className="text-xs text-surface-200 italic pl-3 border-l-2 border-primary/50 leading-relaxed bg-surface-900/30 py-1 rounded-r">
                  &ldquo;{item.claim_quote}&rdquo;
                </blockquote>
              </div>

              {/* Technical Grounding Commentary */}
              <div className="text-xs text-surface-300 leading-relaxed bg-surface-900/50 p-3 rounded-lg border border-border-subtle/40">
                <span className="font-semibold text-white mr-1">Grounding Analysis:</span>
                {item.explanation}
              </div>

              {/* Code Snippet */}
              {item.snippet && (
                <div className="pt-1">
                  <CodeBlock
                    code={item.snippet}
                    language="python"
                    filePath={item.file_path}
                    startLine={item.start_line}
                  />
                </div>
              )}
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
};

