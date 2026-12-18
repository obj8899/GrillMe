import React from "react";
import { CheckCircle2, AlertTriangle, Sparkles } from "lucide-react";
import { ComprehensiveReport, PerformanceBand } from "@/types/report";
import { Card, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";

export interface OverallScoreCardProps {
  report: ComprehensiveReport;
  className?: string;
}

export const OverallScoreCard: React.FC<OverallScoreCardProps> = ({
  report,
  className,
}) => {
  const getBandBadge = (band: PerformanceBand) => {
    switch (band?.toLowerCase()) {
      case "exceptional":
        return {
          variant: "success" as const,
          label: "Exceptional",
          colorText: "text-emerald-400",
          desc: "Demonstrated advanced architectural fluency and strict ground-truth precision.",
        };
      case "proficient":
        return {
          variant: "primary" as const,
          label: "Proficient",
          colorText: "text-accent",
          desc: "Solid architectural understanding with minor isolated gaps.",
        };
      case "developing":
        return {
          variant: "warning" as const,
          label: "Developing",
          colorText: "text-amber-300",
          desc: "Demonstrated core principles with noticeable implementation gaps.",
        };
      case "needs_work":
      default:
        return {
          variant: "danger" as const,
          label: "Needs Work",
          colorText: "text-red-400",
          desc: "Fundamental discrepancies with repository code requiring targeted study.",
        };
    }
  };

  const bandInfo = getBandBadge(report.performance_band);

  return (
    <Card
      variant="elevated"
      className={`border-border-default bg-surface-900/60 shadow-xl overflow-hidden ${className || ""}`}
    >
      <CardContent className="p-6 md:p-8 space-y-6">
        {/* Top summary row: Score & Executive narrative */}
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6 pb-6 border-b border-border-subtle">
          <div className="space-y-2 max-w-2xl">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-primary" />
              <h2 className="text-sm font-semibold uppercase tracking-wider text-surface-400">
                Executive Assessment
              </h2>
            </div>
            <p className="text-sm md:text-base text-surface-100 leading-relaxed font-normal">
              {report.executive_summary}
            </p>
            <p className="text-xs text-surface-400 italic">
              {bandInfo.desc}
            </p>
          </div>

          {/* Overall Score Badge */}
          <div className="flex flex-col items-start md:items-end p-5 rounded-2xl bg-surface-950 border border-border-default shrink-0 min-w-[200px] shadow-inner">
            <span className="text-[11px] font-semibold uppercase tracking-widest text-surface-400 mb-1">
              Overall Score
            </span>
            <div className="flex items-baseline gap-1.5 font-mono">
              <span className={`text-4xl md:text-5xl font-black ${bandInfo.colorText}`}>
                {report.overall_score.toFixed(1)}
              </span>
              <span className="text-sm text-surface-400 font-normal">/ 10.0</span>
            </div>
            <div className="mt-2">
              <Badge variant={bandInfo.variant} size="md" dot>
                {bandInfo.label}
              </Badge>
            </div>
          </div>
        </div>

        {/* Strengths & Critical Growth Areas 2-column breakdown */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-1">
          {/* Top Key Strengths */}
          {report.key_strengths && report.key_strengths.length > 0 && (
            <div className="p-4 rounded-xl bg-emerald-500/5 border border-emerald-500/20 space-y-2.5">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>Primary Technical Strengths</span>
              </div>
              <ul className="space-y-1.5 text-xs text-surface-200">
                {report.key_strengths.map((strength, idx) => (
                  <li key={idx} className="flex items-start gap-2 leading-relaxed">
                    <span className="text-emerald-400 mt-1">•</span>
                    <span>{strength}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Critical Growth Areas */}
          {report.critical_growth_areas && report.critical_growth_areas.length > 0 && (
            <div className="p-4 rounded-xl bg-amber-500/5 border border-amber-500/20 space-y-2.5">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>Critical Growth & Improvement Areas</span>
              </div>
              <ul className="space-y-1.5 text-xs text-surface-200">
                {report.critical_growth_areas.map((area, idx) => (
                  <li key={idx} className="flex items-start gap-2 leading-relaxed">
                    <span className="text-amber-400 mt-1">•</span>
                    <span>{area}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Phase 8E Executive Coaching Assessment & Scope Limitations */}
        {report.executive_assessment && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 border-t border-border-subtle/50 text-xs">
            <div className="p-3.5 rounded-xl bg-surface-950/70 border border-border-subtle space-y-2">
              {report.executive_assessment.top_improvement_opportunity && (
                <div>
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-primary block">
                    Top Improvement Opportunity
                  </span>
                  <p className="text-surface-200 mt-0.5 leading-relaxed">
                    {report.executive_assessment.top_improvement_opportunity}
                  </p>
                </div>
              )}
              {report.executive_assessment.recommended_next_priority && (
                <div className="pt-1 border-t border-border-subtle/40">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-accent block">
                    Recommended Next Priority
                  </span>
                  <p className="text-surface-200 mt-0.5 leading-relaxed">
                    {report.executive_assessment.recommended_next_priority}
                  </p>
                </div>
              )}
            </div>

            {report.executive_assessment.coverage_limitations.length > 0 && (
              <div className="p-3.5 rounded-xl bg-surface-950/70 border border-border-subtle space-y-1.5">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-surface-400 block">
                  Assessment Scope & Coverage Limits
                </span>
                <ul className="space-y-1 text-surface-300 list-disc pl-4">
                  {report.executive_assessment.coverage_limitations.map((lim, lIdx) => (
                    <li key={lIdx} className="leading-relaxed">
                      {lim}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
};

