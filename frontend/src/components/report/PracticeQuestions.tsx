import React from "react";
import { RotateCcw, Target, Lightbulb, FileText } from "lucide-react";
import { RetryPracticeQuestion } from "@/types/report";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";

export interface PracticeQuestionsProps {
  questions: RetryPracticeQuestion[];
  className?: string;
}

export const PracticeQuestions: React.FC<PracticeQuestionsProps> = ({
  questions,
  className,
}) => {
  if (!questions || questions.length === 0) {
    return null;
  }

  const getDifficultyVariant = (diff: string): "default" | "primary" | "warning" => {
    switch (diff?.toLowerCase()) {
      case "senior":
        return "warning";
      case "junior":
        return "default";
      case "medium":
      default:
        return "primary";
    }
  };

  return (
    <Card variant="default" className={`border-border-default bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex items-center justify-between">
        <div className="flex items-center gap-2">
          <RotateCcw className="w-4 h-4 text-primary" />
          <CardTitle className="text-base font-semibold text-white">
            Targeted Practice & Retry Drill Questions
          </CardTitle>
        </div>
        <span className="text-xs text-surface-400">
          {questions.length} self-study {questions.length === 1 ? "question" : "questions"}
        </span>
      </CardHeader>

      <CardContent className="p-6 space-y-4">
        {questions.map((item) => (
          <div
            key={item.question_id}
            className="p-5 rounded-xl bg-surface-950/70 border border-border-subtle space-y-3.5 hover:border-surface-600 transition-colors"
          >
            {/* Header with topic, difficulty, target weakness */}
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex items-center gap-2">
                <Badge variant="default" size="sm">
                  {item.topic}
                </Badge>
                <Badge variant={getDifficultyVariant(item.difficulty)} size="sm">
                  {item.difficulty}
                </Badge>
                {item.is_extension_question && (
                  <Badge variant="outline" size="sm">
                    Extension Drill
                  </Badge>
                )}
              </div>

              {item.code_reference_file && (
                <div className="flex items-center gap-1 font-mono text-[11px] text-accent">
                  <FileText className="w-3.5 h-3.5" />
                  <span>{item.code_reference_file}</span>
                </div>
              )}
            </div>

            {/* Question prompt */}
            <div className="space-y-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-primary">
                Practice Prompt
              </span>
              <p className="text-sm font-semibold text-white leading-relaxed">
                {item.prompt}
              </p>
            </div>

            {/* Target weakness addressed */}
            <div className="flex items-start gap-1.5 text-xs text-amber-300/90 bg-amber-500/5 p-2.5 rounded-lg border border-amber-500/20">
              <Target className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
              <div>
                <strong className="text-amber-300">Target Weakness: </strong>
                <span>{item.target_weakness}</span>
              </div>
            </div>

            {/* Hint & coaching rationale */}
            {item.reason_for_retry && (
              <p className="text-[11px] text-surface-400 leading-relaxed">
                <strong className="text-surface-300">Coaching Reason: </strong>
                {item.reason_for_retry}
                {item.expected_learning_objective && ` — Goal: ${item.expected_learning_objective}`}
              </p>
            )}
            {item.hint && (
              <div className="flex items-start gap-1.5 text-xs text-surface-300 bg-surface-900/50 p-2.5 rounded-lg border border-border-subtle/50">
                <Lightbulb className="w-3.5 h-3.5 text-primary shrink-0 mt-0.5" />
                <div>
                  <strong className="text-surface-200">Study Hint: </strong>
                  <span>{item.hint}</span>
                </div>
              </div>
            )}
          </div>
        ))}
      </CardContent>
    </Card>
  );
};

