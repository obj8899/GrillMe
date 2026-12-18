import React from "react";
import { Compass, Lightbulb } from "lucide-react";
import { RevisionRoadmapItem } from "@/types/report";
import { Badge } from "@/components/common/Badge";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";

export interface RecommendationsSectionProps {
  recommendations: string[];
  roadmap?: RevisionRoadmapItem[];
  className?: string;
}

export const RecommendationsSection: React.FC<RecommendationsSectionProps> = ({
  recommendations,
  roadmap,
  className,
}) => {
  const hasRoadmap = Boolean(roadmap && roadmap.length > 0);
  if ((!recommendations || recommendations.length === 0) && !hasRoadmap) {
    return null;
  }

  return (
    <Card variant="default" className={`border-border-default bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Compass className="w-4 h-4 text-primary" />
          <CardTitle className="text-base font-semibold text-white">
            Personalized Actionable Recommendations
          </CardTitle>
        </div>
        <span className="text-xs text-surface-400">
          Targeted study roadmap
        </span>
      </CardHeader>

      <CardContent className="p-6 space-y-5">
        {hasRoadmap && roadmap && (
          <div className="space-y-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-surface-400">
              Prioritized Revision Plan
            </h4>
            <div className="space-y-3">
              {roadmap.map((item) => (
                <div
                  key={item.priority}
                  className="p-4 rounded-xl bg-surface-950/75 border border-border-subtle space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge variant={item.priority === 1 ? "warning" : "primary"} size="sm">
                        Priority {item.priority}
                      </Badge>
                      <span className="text-sm font-semibold text-white">
                        {item.topic_or_concept}
                      </span>
                    </div>
                    {item.target_files_or_modules.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {item.target_files_or_modules.map((mod, mIdx) => (
                          <span
                            key={mIdx}
                            className="font-mono text-[11px] px-2 py-0.5 rounded bg-surface-900 border border-border-subtle text-accent"
                          >
                            {mod}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                  <p className="text-xs text-surface-300 leading-relaxed">{item.why_it_matters}</p>
                  <p className="text-xs text-surface-100 leading-relaxed">
                    <strong className="text-primary">Action: </strong>
                    {item.what_to_review_and_practice}
                  </p>
                  {item.verification_goal && (
                    <p className="text-[11px] text-emerald-400/90">
                      <strong>Goal: </strong>
                      {item.verification_goal}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {recommendations && recommendations.length > 0 && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {recommendations.map((rec, idx) => (
              <div
                key={idx}
                className="p-4 rounded-xl bg-surface-950/60 border border-border-subtle/80 flex items-start gap-3 hover:border-surface-600 transition-colors"
              >
                <div className="p-2 rounded-lg bg-primary/10 border border-primary/20 text-accent shrink-0 mt-0.5">
                  <Lightbulb className="w-4 h-4" />
                </div>
                <p className="text-xs text-surface-200 leading-relaxed font-normal">
                  {rec}
                </p>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
};

