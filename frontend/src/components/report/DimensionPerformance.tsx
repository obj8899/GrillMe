import React from "react";
import { Sliders, CheckCircle, AlertCircle } from "lucide-react";
import { DimensionSummary } from "@/types/report";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";

export interface DimensionPerformanceProps {
  dimensions: DimensionSummary[];
  className?: string;
}

const DIMENSION_DISPLAY_NAMES: Record<string, string> = {
  technical_accuracy: "Technical Accuracy",
  implementation_depth: "Implementation Depth",
  architectural_clarity: "Architectural Clarity",
  edge_case_awareness: "Edge Case Awareness",
};

export const DimensionPerformance: React.FC<DimensionPerformanceProps> = ({
  dimensions,
  className,
}) => {
  if (!dimensions || dimensions.length === 0) {
    return null;
  }

  const getScoreVariant = (score: number): "success" | "warning" | "danger" => {
    if (score >= 8.0) return "success";
    if (score >= 6.0) return "warning";
    return "danger";
  };

  return (
    <Card variant="default" className={`border-border-default bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4 text-primary" />
          <CardTitle className="text-base font-semibold text-white">
            Rubric Dimensional Analysis
          </CardTitle>
        </div>
        <span className="text-xs text-surface-400 hidden sm:inline">
          Evaluated across 4 core engineering criteria
        </span>
      </CardHeader>

      <CardContent className="p-6 divide-y divide-border-subtle/70 space-y-6">
        {dimensions.map((dim, idx) => {
          const displayName =
            DIMENSION_DISPLAY_NAMES[dim.dimension_name] ||
            dim.dimension_name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
          const isApplicable = dim.applicable !== false;
          const tenScore = dim.ten_scale_score || Number((dim.average_score * 2.0).toFixed(1));
          const percentage = Math.min(100, Math.max(0, Math.round((tenScore / 10.0) * 100)));

          return (
            <div key={dim.dimension_name || idx} className={idx > 0 ? "pt-6 space-y-4" : "space-y-4"}>
              {/* Dimension Name, Scores & Progress */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <h3 className="text-sm font-semibold text-white tracking-tight">
                      {displayName}
                    </h3>
                    {dim.assessed_turns !== undefined && isApplicable && dim.assessed_turns > 0 && (
                      <span className="text-[11px] text-surface-400 font-mono">
                        ({dim.assessed_turns} turn{dim.assessed_turns !== 1 ? "s" : ""})
                      </span>
                    )}
                  </div>

                  {isApplicable ? (
                    <div className="flex items-center gap-2">
                      <Badge variant={getScoreVariant(tenScore)} size="sm">
                        {tenScore.toFixed(1)} / 10.0
                      </Badge>
                      <span className="text-[11px] text-surface-500 font-mono">
                        ({dim.average_score.toFixed(1)} / 5.0)
                      </span>
                    </div>
                  ) : (
                    <Badge variant="default" size="sm">
                      Not Applicable
                    </Badge>
                  )}
                </div>

                {/* Horizontal Progress Bar (only rendered when applicable) */}
                {isApplicable && (
                  <div className="w-full h-2 rounded-full bg-surface-950 border border-border-subtle overflow-hidden">
                    <div
                      className={`h-full transition-all duration-500 ${
                        tenScore >= 8.0
                          ? "bg-gradient-to-r from-primary to-emerald-400"
                          : tenScore >= 6.0
                          ? "bg-gradient-to-r from-primary to-amber-400"
                          : "bg-gradient-to-r from-primary to-red-400"
                      }`}
                      style={{ width: `${percentage}%` }}
                      role="progressbar"
                      aria-valuenow={tenScore}
                      aria-valuemin={0}
                      aria-valuemax={10}
                      aria-label={`${displayName} score`}
                    />
                  </div>
                )}
              </div>

              {/* Qualitative Rationale */}
              {dim.rationale_summary && (
                <p className="text-xs text-surface-300 leading-relaxed bg-surface-950/40 p-3 rounded-lg border border-border-subtle/50">
                  {dim.rationale_summary}
                </p>
              )}

              {/* Strengths & Gaps for this dimension */}
              {(dim.top_strengths.length > 0 || dim.common_gaps.length > 0) && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                  {dim.top_strengths.length > 0 && (
                    <div className="space-y-1">
                      <span className="font-medium text-emerald-400 flex items-center gap-1 text-[11px] uppercase tracking-wider">
                        <CheckCircle className="w-3 h-3" /> Strengths
                      </span>
                      <ul className="space-y-1 pl-4 list-disc text-surface-300 text-[11px]">
                        {dim.top_strengths.map((str, sIdx) => (
                          <li key={sIdx}>{str}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {dim.common_gaps.length > 0 && (
                    <div className="space-y-1">
                      <span className="font-medium text-amber-300 flex items-center gap-1 text-[11px] uppercase tracking-wider">
                        <AlertCircle className="w-3 h-3" /> Improvement Areas
                      </span>
                      <ul className="space-y-1 pl-4 list-disc text-surface-300 text-[11px]">
                        {dim.common_gaps.map((gap, gIdx) => (
                          <li key={gIdx}>{gap}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
};
