import React, { useState } from "react";
import { Layers, ChevronDown, ChevronUp, Award, CheckCircle2, AlertTriangle, GitFork } from "lucide-react";
import { TurnScorecard } from "@/types/report";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/common/Card";
import { Badge } from "@/components/common/Badge";

export interface TurnScorecardsProps {
  scorecards: TurnScorecard[];
  className?: string;
}

export const TurnScorecards: React.FC<TurnScorecardsProps> = ({
  scorecards,
  className,
}) => {
  const [expandedTurns, setExpandedTurns] = useState<Record<number, boolean>>(() => {
    const initial: Record<number, boolean> = {};
    scorecards.forEach((s) => {
      initial[s.turn_index] = true;
    });
    return initial;
  });
  const [expandedAnswers, setExpandedAnswers] = useState<Record<number, boolean>>({});

  if (!scorecards || scorecards.length === 0) {
    return null;
  }

  const toggleTurn = (index: number) => {
    setExpandedTurns((prev) => ({
      ...prev,
      [index]: !prev[index],
    }));
  };

  const getScoreVariant = (score: number): "success" | "warning" | "danger" => {
    if (score >= 8.0) return "success";
    if (score >= 6.0) return "warning";
    return "danger";
  };

  return (
    <Card variant="default" className={`border-border-default bg-surface-900/60 shadow-lg ${className || ""}`}>
      <CardHeader className="py-4 px-6 border-b border-border-subtle flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Layers className="w-4 h-4 text-primary" />
          <CardTitle className="text-base font-semibold text-white">
            Chronological Turn Scorecards
          </CardTitle>
        </div>
        <button
          type="button"
          onClick={() => {
            const allExpanded = Object.values(expandedTurns).every(Boolean);
            const next: Record<number, boolean> = {};
            scorecards.forEach((s) => {
              next[s.turn_index] = !allExpanded;
            });
            setExpandedTurns(next);
          }}
          className="text-xs text-surface-400 hover:text-white transition-colors"
        >
          {Object.values(expandedTurns).every(Boolean) ? "Collapse All" : "Expand All"}
        </button>
      </CardHeader>

      <CardContent className="p-6 space-y-4">
        {(() => {
          const hasDupIndices =
            new Set(scorecards.map((s) => s.turn_index)).size < scorecards.length;
          return scorecards.map((card, seqIdx) => {
            const cardKey = hasDupIndices ? seqIdx : card.turn_index;
            const isExpanded = expandedTurns[cardKey] ?? true;
            const displayTurnNumber = hasDupIndices ? seqIdx + 1 : card.turn_index + 1;

            return (
              <div
                key={`${card.turn_index}_${seqIdx}`}
                className="rounded-xl border border-border-subtle bg-surface-950/70 overflow-hidden"
              >
                {/* Card Toggle Header */}
                <button
                  type="button"
                  onClick={() => toggleTurn(cardKey)}
                className="w-full px-4 py-3 bg-surface-950/90 border-b border-border-subtle flex items-center justify-between text-left hover:bg-surface-900 transition-colors"
                aria-expanded={isExpanded}
              >
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="font-semibold text-xs text-white uppercase tracking-wider">
                    Turn {displayTurnNumber}
                  </span>

                  {card.question_id && (
                    <Badge variant="primary" size="sm">
                      {card.question_id}
                    </Badge>
                  )}

                  <Badge variant="default" size="sm">
                    {card.topic.replace(/_/g, " ")}
                  </Badge>

                  {card.is_follow_up && (
                    <Badge variant="warning" size="sm" dot>
                      <GitFork className="w-3 h-3 mr-1" />
                      Follow-up
                    </Badge>
                  )}

                  <Badge variant={getScoreVariant(card.overall_score)} size="sm">
                    <Award className="w-3 h-3 mr-1" />
                    {card.overall_score.toFixed(1)} / 10
                  </Badge>
                </div>

                <div className="flex items-center gap-1.5 text-xs text-surface-400">
                  <span>{isExpanded ? "Hide" : "Details"}</span>
                  {isExpanded ? (
                    <ChevronUp className="w-4 h-4" />
                  ) : (
                    <ChevronDown className="w-4 h-4" />
                  )}
                </div>
              </button>

              {/* Card Body */}
              {isExpanded && (
                <div className="p-4 space-y-3.5 text-xs">
                  {/* Question */}
                  <div className="space-y-1">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-primary">
                      Question Asked
                    </span>
                    <p className="text-surface-100 leading-relaxed font-medium">
                      {card.question}
                    </p>
                  </div>

                  {/* Applicable Rubric Dimensions */}
                  {card.applicable_dimensions && card.applicable_dimensions.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-surface-400 mr-1">
                        Assessed Criteria:
                      </span>
                      {card.applicable_dimensions.map((d) => (
                        <span
                          key={d}
                          className="text-[10px] px-2 py-0.5 rounded bg-surface-900 border border-border-subtle text-surface-300"
                        >
                          {d.replace(/_/g, " ")}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Full Candidate Answer (expandable preview when long) */}
                  {(card.full_candidate_answer || card.candidate_answer_excerpt) && (() => {
                    const fullText = card.full_candidate_answer || card.candidate_answer_excerpt;
                    const isLong = fullText.length > 320;
                    const showFull = Boolean(expandedAnswers[card.turn_index]) || !isLong;
                    const displayText = showFull ? fullText : `${fullText.slice(0, 320)}...`;
                    return (
                      <div className="space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-semibold uppercase tracking-wider text-surface-400">
                            {isLong ? "Candidate Response" : "Candidate Response Excerpt"}
                          </span>
                          {isLong && (
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedAnswers((prev) => ({
                                  ...prev,
                                  [card.turn_index]: !prev[card.turn_index],
                                }))
                              }
                              className="text-[11px] text-accent hover:underline"
                            >
                              {showFull ? "Collapse Response" : `Show Full Response (${fullText.length} chars)`}
                            </button>
                          )}
                        </div>
                        <p className="text-surface-300 leading-relaxed bg-surface-900/40 p-2.5 rounded border border-border-subtle/40 font-mono text-[11px] whitespace-pre-wrap">
                          {displayText}
                        </p>
                      </div>
                    );
                  })()}

                  {/* Turn Strengths & Gaps */}
                  {(card.key_strengths.length > 0 || card.key_gaps.length > 0) && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1 border-t border-border-subtle/40">
                      {card.key_strengths.length > 0 && (
                        <div className="space-y-1">
                          <span className="text-[11px] font-semibold text-emerald-400 flex items-center gap-1">
                            <CheckCircle2 className="w-3 h-3" /> Observed Strengths
                          </span>
                          <ul className="space-y-0.5 text-surface-300 list-disc pl-4 text-[11px]">
                            {card.key_strengths.map((str, sIdx) => (
                              <li key={sIdx}>{str}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {card.key_gaps.length > 0 && (
                        <div className="space-y-1">
                          <span className="text-[11px] font-semibold text-amber-300 flex items-center gap-1">
                            <AlertTriangle className="w-3 h-3" /> Identified Gaps
                          </span>
                          <ul className="space-y-0.5 text-surface-300 list-disc pl-4 text-[11px]">
                            {card.key_gaps.map((gap, gIdx) => (
                              <li key={gIdx}>{gap}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Phase 8E Unsupported Claims, Coaching Improvement & Grounded Outline */}
                  {(card.unsupported_claims?.length ||
                    card.recommended_improvement ||
                    card.suggested_answer_outline) && (
                    <div className="space-y-2.5 pt-2 border-t border-border-subtle/40">
                      {card.unsupported_claims && card.unsupported_claims.length > 0 && (
                        <div className="text-[11px] text-amber-200 bg-amber-500/5 p-2.5 rounded border border-amber-500/20">
                          <strong className="text-amber-300">Unsupported Technical Claims: </strong>
                          {card.unsupported_claims.join("; ")}
                        </div>
                      )}
                      {card.recommended_improvement && (
                        <p className="text-[11px] text-surface-200">
                          <strong className="text-primary">Recommended Improvement: </strong>
                          {card.recommended_improvement}
                        </p>
                      )}
                      {card.suggested_answer_outline && (
                        <div className="p-3 rounded-lg bg-surface-900/60 border border-border-subtle space-y-1.5 text-[11px]">
                          <span className="font-semibold uppercase tracking-wider text-accent block text-[10px]">
                            Suggested Answer Outline
                          </span>
                          {card.suggested_answer_outline.core_point && (
                            <p className="text-surface-200">
                              <strong>Core Point: </strong>
                              {card.suggested_answer_outline.core_point}
                            </p>
                          )}
                          {card.suggested_answer_outline.supporting_repository_evidence.length > 0 && (
                            <p className="text-surface-300 font-mono">
                              <strong>Evidence: </strong>
                              {card.suggested_answer_outline.supporting_repository_evidence.join(", ")}
                            </p>
                          )}
                          {card.suggested_answer_outline.illustrative_example_answer &&
                            card.suggested_answer_outline.evidence_sufficient_for_example && (
                              <p className="text-emerald-200/90 italic pt-1 border-t border-border-subtle/40">
                                <strong>Illustrative Example Answer: </strong>
                                {card.suggested_answer_outline.illustrative_example_answer}
                              </p>
                            )}
                          {card.suggested_answer_outline.outline_note && (
                            <p className="text-surface-400">
                              {card.suggested_answer_outline.outline_note}
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
          });
        })()}
      </CardContent>
    </Card>
  );
};

