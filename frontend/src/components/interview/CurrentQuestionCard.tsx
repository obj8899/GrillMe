import React from "react";
import { clsx } from "clsx";
import ReactMarkdown from "react-markdown";
import { MessageSquareText, HelpCircle, GitFork, Lightbulb, Sparkles } from "lucide-react";
import { Badge } from "@/components/common/Badge";
import { Card, CardHeader, CardContent } from "@/components/common/Card";
import { Skeleton } from "@/components/common/Skeleton";

export interface CurrentQuestionCardProps {
  question: string | null;
  turnIndex: number;
  maxTurns: number;
  topic?: string | null;
  isFollowUp?: boolean;
  isLoading?: boolean;
  className?: string;
}

export const CurrentQuestionCard: React.FC<CurrentQuestionCardProps> = ({
  question,
  turnIndex,
  maxTurns,
  topic,
  isFollowUp = false,
  isLoading = false,
  className,
}) => {
  if (isLoading) {
    return (
      <Card
        variant="elevated"
        className={clsx(
          "border-primary/40 bg-surface-900/60 shadow-lg shadow-primary/5 animate-pulse",
          className
        )}
        role="region"
        aria-label="Generating question"
      >
        <CardHeader className="flex items-center justify-between py-3.5 px-5 bg-surface-900/80 border-b border-border-subtle">
          <div className="flex items-center gap-2">
            <Skeleton className="w-24 h-5 rounded-full" />
            <Skeleton className="w-28 h-5 rounded-full" />
          </div>
          <Skeleton className="w-20 h-4 rounded" />
        </CardHeader>
        <CardContent className="p-6 space-y-4">
          <div className="flex items-center gap-2 text-accent text-sm font-medium">
            <Sparkles className="w-4 h-4 animate-spin" />
            <span>Formulating technical question from repository context...</span>
          </div>
          <Skeleton className="w-full h-4 rounded" />
          <Skeleton className="w-5/6 h-4 rounded" />
          <Skeleton className="w-3/4 h-4 rounded" />
        </CardContent>
      </Card>
    );
  }

  if (!question) {
    return null;
  }

  return (
    <Card
      variant="elevated"
      className={clsx(
        "border-primary/50 bg-surface-900/70 shadow-xl shadow-primary/10 relative overflow-hidden transition-all duration-200",
        className
      )}
      role="region"
      aria-label="Current Interview Question"
    >
      {/* Decorative top accent glow line */}
      <div className="absolute top-0 inset-x-0 h-0.5 bg-gradient-to-r from-primary via-accent to-primary" />

      <CardHeader className="py-3.5 px-5 bg-surface-950/60 border-b border-border-subtle flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="primary" size="md" className="font-semibold tracking-wide">
            <MessageSquareText className="w-3.5 h-3.5 mr-1" />
            Question {Math.max(1, turnIndex)} of {Math.max(1, maxTurns)}
          </Badge>

          {topic && (
            <Badge variant="default" size="md">
              <span className="text-surface-400 font-normal mr-1">Topic:</span>
              <span className="text-surface-200 font-medium capitalize">{topic.replace(/_/g, " ")}</span>
            </Badge>
          )}

          {isFollowUp && (
            <Badge variant="warning" size="md" dot>
              <GitFork className="w-3 h-3 mr-1" />
              Adaptive Follow-up
            </Badge>
          )}
        </div>

        <span className="text-xs text-surface-400 flex items-center gap-1">
          <HelpCircle className="w-3.5 h-3.5 text-surface-500" />
          <span>Active Turn</span>
        </span>
      </CardHeader>

      <CardContent className="p-6">
        <div className="prose prose-invert max-w-none text-white text-base leading-relaxed tracking-normal">
          <ReactMarkdown
            components={{
              p: ({ children }) => <p className="mb-3 last:mb-0 text-surface-100 font-normal leading-relaxed">{children}</p>,
              code: ({ children }) => (
                <code className="px-1.5 py-0.5 rounded bg-surface-800 text-accent font-mono text-sm border border-border-subtle">
                  {children}
                </code>
              ),
              pre: ({ children }) => (
                <pre className="p-3 my-2 rounded-lg bg-surface-950 border border-border-default overflow-x-auto text-xs font-mono text-surface-200">
                  {children}
                </pre>
              ),
              ul: ({ children }) => <ul className="list-disc pl-5 my-2 space-y-1 text-surface-200">{children}</ul>,
              ol: ({ children }) => <ol className="list-decimal pl-5 my-2 space-y-1 text-surface-200">{children}</ol>,
            }}
          >
            {question}
          </ReactMarkdown>
        </div>

        {/* Guidance tip for the candidate */}
        <div className="mt-5 pt-4 border-t border-border-subtle/60 flex items-start gap-2.5 text-xs text-surface-400 bg-surface-950/40 p-3 rounded-lg border border-border-subtle/40">
          <Lightbulb className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div className="leading-relaxed">
            <span className="text-surface-300 font-medium">Tips:</span> Explain your concrete architectural and implementation decisions. Ground your answers in specific files, classes, or patterns from your repository.
          </div>
        </div>
      </CardContent>
    </Card>
  );
};

