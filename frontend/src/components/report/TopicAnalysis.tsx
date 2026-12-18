import React from "react";
import { FolderGit2, CheckCircle2, AlertTriangle, HelpCircle } from "lucide-react";
import { TopicPerformance } from "@/types/report";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";

export interface TopicAnalysisProps {
  topics: TopicPerformance[];
  strongTopics?: string[];
  weakTopics?: string[];
  className?: string;
}

export const TopicAnalysis: React.FC<TopicAnalysisProps> = ({
  topics,
  strongTopics = [],
  weakTopics = [],
  className,
}) => {
  if (!topics || topics.length === 0) {
    return null;
  }

  return (
    <Card variant="default" className={`border-border-default bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <FolderGit2 className="w-4 h-4 text-primary" />
          <CardTitle className="text-base font-semibold text-white">
            Architectural Component & Topic Analysis
          </CardTitle>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {strongTopics.length > 0 && (
            <Badge variant="success" size="sm">
              {strongTopics.length} Proficient {strongTopics.length === 1 ? "Topic" : "Topics"}
            </Badge>
          )}
          {weakTopics.length > 0 && (
            <Badge variant="warning" size="sm">
              {weakTopics.length} Focus {weakTopics.length === 1 ? "Area" : "Areas"}
            </Badge>
          )}
        </div>
      </CardHeader>

      <CardContent className="p-6 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {topics.map((topic) => {
            const isProficient = topic.status === "proficient";

            return (
              <div
                key={topic.topic_name}
                className="p-4 rounded-xl bg-surface-950/60 border border-border-subtle space-y-3.5 hover:border-surface-600 transition-colors"
              >
                {/* Topic Header */}
                <div className="flex items-start justify-between gap-3">
                  <div className="space-y-0.5">
                    <h3 className="text-sm font-semibold text-white tracking-tight">
                      {topic.topic_name}
                    </h3>
                    <span className="text-[11px] text-surface-400">
                      {topic.turns_count} {topic.turns_count === 1 ? "turn" : "turns"} evaluated
                    </span>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <Badge variant={isProficient ? "success" : "warning"} size="sm" dot>
                      {isProficient ? "Proficient" : "Needs Review"}
                    </Badge>
                    <span className="text-xs font-mono font-bold text-white">
                      {topic.average_score.toFixed(1)} <span className="text-[10px] text-surface-500 font-normal">/ 10</span>
                    </span>
                  </div>
                </div>

                {/* Questions presented on this topic */}
                {topic.questions_asked && topic.questions_asked.length > 0 && (
                  <div className="space-y-1">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-surface-400 flex items-center gap-1">
                      <HelpCircle className="w-3 h-3 text-primary" /> Questions Tested
                    </span>
                    <ul className="space-y-1 text-xs text-surface-300">
                      {topic.questions_asked.map((q, qIdx) => (
                        <li key={qIdx} className="line-clamp-2 italic text-[11px] text-surface-300 bg-surface-900/50 p-1.5 rounded border border-border-subtle/40">
                          &ldquo;{q}&rdquo;
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Strengths & Weaknesses */}
                <div className="space-y-2 pt-2 border-t border-border-subtle/50 text-[11px]">
                  {topic.strengths.length > 0 && (
                    <div className="flex items-start gap-1.5 text-surface-300">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                      <div>
                        <span className="font-medium text-emerald-400">Strengths: </span>
                        <span>{topic.strengths.join(", ")}</span>
                      </div>
                    </div>
                  )}

                  {topic.weaknesses.length > 0 && (
                    <div className="flex items-start gap-1.5 text-surface-300">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-300 shrink-0 mt-0.5" />
                      <div>
                        <span className="font-medium text-amber-300">Gaps: </span>
                        <span>{topic.weaknesses.join(", ")}</span>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
};

