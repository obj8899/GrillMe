import React, { useState } from "react";
import { clsx } from "clsx";
import ReactMarkdown from "react-markdown";
import {
  CheckCircle2,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FileCode,
  Award,
  Layers,
  Sparkles,
  User,
  Bot,
} from "lucide-react";
import { TurnResponse, EvidenceCitation } from "@/types/interview";
import { Badge } from "@/components/common/Badge";
import { Card, CardContent } from "@/components/common/Card";
import { CodeBlock } from "@/components/common/CodeBlock";

export interface InterviewTurnHistoryProps {
  turns: TurnResponse[];
  className?: string;
}

export const InterviewTurnHistory: React.FC<InterviewTurnHistoryProps> = ({
  turns,
  className,
}) => {
  const [expandedTurns, setExpandedTurns] = useState<Record<number, boolean>>(() => {
    // By default, leave all turns expanded
    const initial: Record<number, boolean> = {};
    turns.forEach((t) => {
      initial[t.turn_index] = true;
    });
    return initial;
  });

  if (!turns || turns.length === 0) {
    return null;
  }

  const toggleTurn = (index: number) => {
    setExpandedTurns((prev) => ({
      ...prev,
      [index]: !prev[index],
    }));
  };

  const getScoreVariant = (score: number | null | undefined): "success" | "warning" | "danger" | "default" => {
    if (score === null || score === undefined) return "default";
    if (score >= 8.0) return "success";
    if (score >= 6.0) return "warning";
    return "danger";
  };

  return (
    <div className={clsx("space-y-5", className)} aria-label="Completed Interview Turns">
      <div className="flex items-center justify-between px-1">
        <h3 className="text-sm font-semibold text-surface-200 uppercase tracking-wider flex items-center gap-2">
          <Layers className="w-4 h-4 text-primary" />
          <span>Interview History ({turns.length} {turns.length === 1 ? "turn" : "turns"} completed)</span>
        </h3>
        <button
          type="button"
          onClick={() => {
            const allExpanded = Object.values(expandedTurns).every(Boolean);
            const next: Record<number, boolean> = {};
            turns.forEach((t) => {
              next[t.turn_index] = !allExpanded;
            });
            setExpandedTurns(next);
          }}
          className="text-xs text-surface-400 hover:text-white transition-colors"
        >
          {Object.values(expandedTurns).every(Boolean) ? "Collapse All" : "Expand All"}
        </button>
      </div>

      <div className="space-y-4">
        {turns.map((turn) => {
          const isExpanded = expandedTurns[turn.turn_index] ?? true;
          const score = turn.score;
          const evalData = turn.evaluation;
          const citations: EvidenceCitation[] = (evalData?.citations as EvidenceCitation[]) || [];
          const strengths: string[] = (evalData?.strengths as string[]) || [];
          const weaknesses: string[] =
            (evalData?.weaknesses as string[]) || (evalData?.gaps as string[]) || [];

          return (
            <Card
              key={turn.turn_index}
              variant="default"
              className="border-border-default bg-surface-900/60 overflow-hidden transition-all duration-200"
            >
              {/* Turn Header */}
              <button
                type="button"
                onClick={() => toggleTurn(turn.turn_index)}
                className="w-full px-5 py-3.5 bg-surface-950/70 border-b border-border-subtle flex items-center justify-between text-left hover:bg-surface-900/80 transition-colors"
                aria-expanded={isExpanded}
              >
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="font-semibold text-sm text-white">
                    Turn {turn.turn_index}
                  </span>

                  {turn.topic && (
                    <Badge variant="default" size="sm">
                      {turn.topic.replace(/_/g, " ")}
                    </Badge>
                  )}

                  {turn.is_follow_up && (
                    <Badge variant="warning" size="sm" dot>
                      Adaptive Follow-up
                    </Badge>
                  )}

                  {score !== null && score !== undefined && (
                    <Badge variant={getScoreVariant(score)} size="sm">
                      <Award className="w-3 h-3 mr-1" />
                      {score.toFixed(1)} / 10
                    </Badge>
                  )}
                </div>

                <div className="flex items-center gap-2 text-surface-400 text-xs">
                  <span>{isExpanded ? "Hide Details" : "Show Details"}</span>
                  {isExpanded ? (
                    <ChevronUp className="w-4 h-4 text-surface-400" />
                  ) : (
                    <ChevronDown className="w-4 h-4 text-surface-400" />
                  )}
                </div>
              </button>

              {/* Turn Body */}
              {isExpanded && (
                <CardContent className="p-5 space-y-5">
                  {/* Question */}
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-primary flex items-center gap-1.5">
                      <Bot className="w-3.5 h-3.5" />
                      <span>Interviewer Question</span>
                    </div>
                    <div className="p-3.5 rounded-lg bg-surface-950 border border-border-subtle/80 text-sm text-surface-100 leading-relaxed">
                      <ReactMarkdown
                        components={{
                          p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
                          code: ({ children }) => (
                            <code className="px-1.5 py-0.5 rounded bg-surface-800 text-accent font-mono text-xs">
                              {children}
                            </code>
                          ),
                        }}
                      >
                        {turn.question}
                      </ReactMarkdown>
                    </div>
                  </div>

                  {/* Candidate Answer */}
                  {turn.candidate_answer && (
                    <div className="space-y-1.5">
                      <div className="text-xs font-semibold uppercase tracking-wider text-surface-300 flex items-center gap-1.5">
                        <User className="w-3.5 h-3.5 text-accent" />
                        <span>Your Submitted Answer</span>
                      </div>
                      <div className="p-3.5 rounded-lg bg-surface-950/50 border border-border-subtle text-sm text-surface-200 leading-relaxed font-sans whitespace-pre-wrap">
                        {turn.candidate_answer}
                      </div>
                    </div>
                  )}

                  {/* Evaluation / Feedback */}
                  {(turn.feedback || evalData) && (
                    <div className="pt-3 border-t border-border-subtle space-y-3">
                      <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-accent">
                        <Sparkles className="w-3.5 h-3.5" />
                        <span>Turn Evaluation & Grounding</span>
                      </div>

                      {turn.feedback && (
                        <div className="p-3 rounded-lg bg-primary/5 border border-primary/20 text-xs text-surface-200 leading-relaxed">
                          <p className="font-medium text-white mb-1">Feedback Summary:</p>
                          <p>{turn.feedback}</p>
                        </div>
                      )}

                      {/* Strengths & Weaknesses Grid */}
                      {(strengths.length > 0 || weaknesses.length > 0) && (
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
                          {strengths.length > 0 && (
                            <div className="p-3 rounded-lg bg-emerald-500/5 border border-emerald-500/20 text-xs space-y-1.5">
                              <span className="font-semibold text-emerald-400 flex items-center gap-1">
                                <CheckCircle2 className="w-3.5 h-3.5" />
                                Demonstrated Strengths
                              </span>
                              <ul className="space-y-1 text-surface-300 list-disc pl-4">
                                {strengths.map((str, idx) => (
                                  <li key={idx}>{str}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          {weaknesses.length > 0 && (
                            <div className="p-3 rounded-lg bg-amber-500/5 border border-amber-500/20 text-xs space-y-1.5">
                              <span className="font-semibold text-amber-300 flex items-center gap-1">
                                <AlertTriangle className="w-3.5 h-3.5" />
                                Technical Gaps / Improvement Areas
                              </span>
                              <ul className="space-y-1 text-surface-300 list-disc pl-4">
                                {weaknesses.map((weak, idx) => (
                                  <li key={idx}>{weak}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Evidence Citations */}
                      {citations.length > 0 && (
                        <div className="pt-2 space-y-2">
                          <span className="text-xs font-semibold text-surface-300 flex items-center gap-1">
                            <FileCode className="w-3.5 h-3.5 text-primary" />
                            Repository Grounding Citations ({citations.length})
                          </span>
                          <div className="space-y-2">
                            {citations.map((citation, cIdx) => (
                              <div
                                key={cIdx}
                                className="rounded-lg border border-border-subtle bg-surface-950 p-2.5 text-xs"
                              >
                                <div className="flex items-center justify-between font-mono text-[11px] text-surface-300 mb-1">
                                  <span className="truncate text-accent font-semibold">
                                    {citation.file_path}
                                  </span>
                                  {citation.start_line && (
                                    <span className="text-surface-500">
                                      Lines {citation.start_line}
                                      {citation.end_line ? `–${citation.end_line}` : ""}
                                    </span>
                                  )}
                                </div>
                                {citation.snippet && (
                                  <CodeBlock
                                    code={citation.snippet}
                                    language="python"
                                    filePath={citation.file_path}
                                    startLine={citation.start_line}
                                  />
                                )}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </CardContent>
              )}
            </Card>
          );
        })}
      </div>
    </div>
  );
};
