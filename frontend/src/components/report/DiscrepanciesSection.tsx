import React from "react";
import { AlertOctagon, CheckCircle2, ArrowRight } from "lucide-react";
import { ClaimReviewItem, DiscrepancyExplanation, DiscrepancySeverity } from "@/types/report";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";
import { CodeBlock } from "@/components/common/CodeBlock";

export interface DiscrepanciesSectionProps {
  discrepancies: DiscrepancyExplanation[];
  claimReviews?: ClaimReviewItem[];
  className?: string;
}

export const DiscrepanciesSection: React.FC<DiscrepanciesSectionProps> = ({
  discrepancies,
  claimReviews,
  className,
}) => {
  const hasClaims = Boolean(claimReviews && claimReviews.length > 0);
  if ((!discrepancies || discrepancies.length === 0) && !hasClaims) {
    return (
      <Card variant="default" className={`border-emerald-500/20 bg-emerald-500/5 ${className || ""}`}>
        <CardContent className="p-5 flex items-center gap-3 text-xs text-emerald-300">
          <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
          <span>
            <strong>Zero Factual Contradictions:</strong> No technical assertions made during this interview contradicted the actual repository implementation.
          </span>
        </CardContent>
      </Card>
    );
  }

  const getSeverityBadge = (severity: DiscrepancySeverity) => {
    const s = String(severity || "").toLowerCase();
    if (s === "critical" || s === "high") {
      return { variant: "danger" as const, label: "Critical Discrepancy" };
    }
    if (s === "moderate") {
      return { variant: "warning" as const, label: "Moderate Discrepancy" };
    }
    return { variant: "default" as const, label: "Minor Discrepancy" };
  };

  return (
    <Card variant="default" className={`border-red-500/30 bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex items-center justify-between">
        <div className="flex items-center gap-2">
          <AlertOctagon className="w-4 h-4 text-red-400" />
          <CardTitle className="text-base font-semibold text-white">
            Codebase Discrepancies & Contradictions
          </CardTitle>
        </div>
        <span className="text-xs text-red-300">
          {discrepancies.length} {discrepancies.length === 1 ? "contradiction identified" : "contradictions identified"}
        </span>
      </CardHeader>

      <CardContent className="p-6 space-y-6">
        {discrepancies.length === 0 && (
          <div className="p-4 rounded-xl bg-emerald-500/5 border border-emerald-500/20 flex items-center gap-3 text-xs text-emerald-300">
            <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
            <span>
              <strong>Zero Factual Contradictions:</strong> No technical assertions contradicted verified repository implementation.
            </span>
          </div>
        )}

        {discrepancies.map((disc, idx) => {
          const badge = getSeverityBadge(disc.severity);

          return (
            <div
              key={idx}
              className="p-5 rounded-xl bg-surface-950/80 border border-red-500/20 space-y-4"
            >
              {/* Header */}
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div className="flex items-center gap-2">
                  <Badge variant={badge.variant} size="sm" dot>
                    {badge.label}
                  </Badge>
                  {disc.is_resolved && (
                    <Badge variant="success" size="sm">
                      Resolved in Follow-up
                    </Badge>
                  )}
                  <span className="text-xs font-semibold text-surface-200 uppercase tracking-wider">
                    {disc.topic}
                  </span>
                </div>

                {disc.citation?.file_path && (
                  <span className="font-mono text-xs text-accent">
                    {disc.citation.file_path}
                    {disc.citation.start_line && `:${disc.citation.start_line}`}
                  </span>
                )}
              </div>

              {/* Side-by-side: Claim vs Reality */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="p-3.5 rounded-lg bg-red-500/5 border border-red-500/20 space-y-1">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-red-400 block">
                    Candidate Assertion
                  </span>
                  <p className="text-xs text-surface-200 leading-relaxed italic">
                    &ldquo;{disc.candidate_assertion}&rdquo;
                  </p>
                </div>

                <div className="p-3.5 rounded-lg bg-emerald-500/5 border border-emerald-500/20 space-y-1">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400 block">
                    Actual Codebase Implementation
                  </span>
                  <p className="text-xs text-surface-200 leading-relaxed">
                    {disc.codebase_reality}
                  </p>
                </div>
              </div>

              {/* Code Citation */}
              {disc.citation?.snippet && (
                <div className="space-y-1.5">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-surface-400">
                    Contradicting Code Reference
                  </span>
                  <CodeBlock
                    code={disc.citation.snippet}
                    language="python"
                    filePath={disc.citation.file_path}
                    startLine={disc.citation.start_line}
                  />
                </div>
              )}

              {/* Conceptual Explanation & Remediation */}
              <div className="space-y-2 text-xs bg-surface-900/60 p-3.5 rounded-lg border border-border-subtle/40">
                <p className="text-surface-200 leading-relaxed">
                  <strong className="text-white">Why this matters: </strong>
                  {disc.conceptual_explanation}
                </p>
                {disc.resolution_note && (
                  <p className="text-emerald-300 text-xs">
                    <strong>Resolution: </strong>
                    {disc.resolution_note}
                  </p>
                )}
                <div className="flex items-start gap-1.5 text-accent pt-1">
                  <ArrowRight className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>
                    <strong>Remediation Advice: </strong> {disc.remediation_advice}
                  </span>
                </div>
              </div>
            </div>
          );
        })}

        {hasClaims && claimReviews && (
          <div className="pt-2 border-t border-border-subtle/60 space-y-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-surface-400">
              Epistemic Claim Verification Summary ({claimReviews.length})
            </h4>
            <div className="space-y-2">
              {claimReviews.map((cr, cIdx) => (
                <div
                  key={`${cr.claim_id}_${cIdx}`}
                  className="p-3 rounded-lg bg-surface-950/60 border border-border-subtle text-xs space-y-1"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-surface-400">
                      Turn #{cr.turn_number} · {cr.topic}
                    </span>
                    <Badge
                      variant={
                        cr.evidence_basis === "contradicted"
                          ? "danger"
                          : cr.evidence_basis === "verified_implementation" ||
                            cr.evidence_basis === "documented"
                          ? "success"
                          : "default"
                      }
                      size="sm"
                    >
                      {cr.evidence_basis.replace(/_/g, " ")}
                      {cr.is_retracted_or_resolved ? " (resolved)" : ""}
                    </Badge>
                  </div>
                  <p className="text-surface-200">{cr.statement}</p>
                  <p className="text-[11px] text-surface-400">{cr.explanation}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
};
