import React, { useState } from "react";
import {
  Sparkles,
  GitBranch,
  Sliders,
  CheckCircle,
  Play,
  User,
  Hash,
} from "lucide-react";
import { CreateInterviewRequest } from "@/types/interview";
import { ReadyRepository } from "@/store/sessionStore";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { Badge } from "@/components/common/Badge";

export interface InterviewConfigFormProps {
  repository: ReadyRepository;
  onSubmit: (config: CreateInterviewRequest) => void;
  isLoading?: boolean;
  isSubmitting?: boolean;
  onSelectDifferentRepo?: () => void;
}

const INTERVIEW_TRACKS = [
  {
    id: "system_design",
    name: "System Design & Architecture",
    description: "Evaluates subsystem isolation, database schemas, scaling, and architectural boundaries.",
  },
  {
    id: "architecture",
    name: "Architecture & Component Boundaries",
    description: "Probes design patterns, coupling, domain models, and technical trade-offs.",
  },
  {
    id: "codebase_walkthrough",
    name: "Codebase Walkthrough & Internals",
    description: "Deep dive into real algorithms, specific classes, functions, and module flow.",
  },
];

const DIFFICULTY_LEVELS = [
  { id: "junior", label: "Junior", description: "Fundamental patterns & basic implementation flow" },
  { id: "medium", label: "Mid-Level", description: "Design trade-offs, edge cases, and architectural clarity" },
  { id: "senior", label: "Senior", description: "System scaling, failure modes, consistency, and rigorous trade-offs" },
];

const QUESTION_COUNT_OPTIONS = [
  { count: 3, label: "Quick Drill", desc: "3 core questions" },
  { count: 5, label: "Standard Interview", desc: "5 core questions" },
  { count: 8, label: "Deep Evaluation", desc: "8 core questions" },
];

export const InterviewConfigForm: React.FC<InterviewConfigFormProps> = ({
  repository,
  onSubmit,
  isLoading = false,
  isSubmitting = false,
  onSelectDifferentRepo,
}) => {
  const isBusy = isLoading || isSubmitting;
  const [interviewType, setInterviewType] = useState<string>("system_design");
  const [difficulty, setDifficulty] = useState<string>("medium");
  const [maxTurns, setMaxTurns] = useState<number>(5);
  const [maxFollowUps, setMaxFollowUps] = useState<number>(2);
  const [initialTopic, setInitialTopic] = useState<string>("");
  const [candidateId, setCandidateId] = useState<string>("");

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const payload: CreateInterviewRequest = {
      repo_id: repository.repo_id,
      repo_url: repository.repo_url,
      interview_type: interviewType,
      difficulty,
      max_turns: maxTurns,
      max_follow_ups: maxFollowUps,
      initial_topic: initialTopic.trim() || undefined,
      candidate_id: candidateId.trim() || undefined,
    };
    onSubmit(payload);
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {/* Selected Repository Context Banner */}
      <Card variant="default" className="border-border-default bg-surface-900/60 shadow-md">
        <CardContent className="pt-5 pb-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary shrink-0">
                <GitBranch className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="font-bold text-white text-base font-mono">
                    {repository.full_name || repository.repo_id}
                  </span>
                  <Badge variant="success" size="sm" dot>
                    Ground-Truth Ready
                  </Badge>
                </div>
                <div className="flex items-center gap-3 text-xs text-surface-400 mt-0.5 flex-wrap">
                  {repository.default_branch && (
                    <span>branch: <span className="text-surface-300 font-mono">{repository.default_branch}</span></span>
                  )}
                  {repository.total_chunks !== undefined && (
                    <span>• {repository.total_chunks} indexed chunks</span>
                  )}
                  {repository.languages && repository.languages.length > 0 && (
                    <span>• {repository.languages.join(", ")}</span>
                  )}
                </div>
              </div>
            </div>

            {onSelectDifferentRepo && (
              <Button
                variant="outline"
                size="sm"
                onClick={onSelectDifferentRepo}
                disabled={isBusy}
                className="self-start sm:self-auto shrink-0"
              >
                Change Repository
              </Button>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Track Selection */}
      <Card variant="default" className="border-border-default shadow-md">
        <CardHeader>
          <div className="flex items-center gap-2 mb-1">
            <div className="p-1 rounded bg-primary/10 text-primary">
              <Sliders className="w-4 h-4" />
            </div>
            <CardTitle className="text-base">Interview Track</CardTitle>
          </div>
          <CardDescription>
            Select the technical angle and evaluation focus for your codebase mock interview.
          </CardDescription>
        </CardHeader>
        <CardContent className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {INTERVIEW_TRACKS.map((track) => {
            const isSelected = interviewType === track.id;
            return (
              <button
                key={track.id}
                type="button"
                onClick={() => setInterviewType(track.id)}
                disabled={isLoading}
                className={`flex flex-col text-left p-4 rounded-lg border transition-all ${isSelected
                    ? "bg-primary/10 border-primary shadow-sm shadow-primary/10"
                    : "bg-surface-950/40 border-border-subtle hover:border-surface-600 hover:bg-surface-800/40"
                  } ${isLoading ? "opacity-60 cursor-not-allowed" : ""}`}
              >
                <div className="flex items-center justify-between w-full mb-1">
                  <span className={`text-xs font-semibold ${isSelected ? "text-primary" : "text-white"}`}>
                    {track.name}
                  </span>
                  {isSelected && <CheckCircle className="w-4 h-4 text-primary shrink-0" />}
                </div>
                <p className="text-[11px] text-surface-400 leading-relaxed">
                  {track.description}
                </p>
              </button>
            );
          })}
        </CardContent>
      </Card>

      {/* Difficulty & Scope Configuration */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Difficulty */}
        <Card variant="default" className="border-border-default shadow-md">
          <CardHeader>
            <CardTitle className="text-sm">Target Seniority / Difficulty</CardTitle>
            <CardDescription className="text-xs">
              Calibrates question depth, expected rigor, and grading rubrics.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {DIFFICULTY_LEVELS.map((lvl) => {
              const isSelected = difficulty === lvl.id;
              return (
                <button
                  key={lvl.id}
                  type="button"
                  onClick={() => setDifficulty(lvl.id)}
                  disabled={isLoading}
                  className={`w-full flex items-center justify-between p-3 rounded-lg border text-left transition-all ${isSelected
                      ? "bg-primary/10 border-primary"
                      : "bg-surface-950/40 border-border-subtle hover:border-surface-600"
                    } ${isLoading ? "opacity-60 cursor-not-allowed" : ""}`}
                >
                  <div className="space-y-0.5">
                    <span className={`text-xs font-semibold ${isSelected ? "text-primary" : "text-surface-200"}`}>
                      {lvl.label}
                    </span>
                    <p className="text-[11px] text-surface-400">{lvl.description}</p>
                  </div>
                  {isSelected && <CheckCircle className="w-4 h-4 text-primary shrink-0 ml-2" />}
                </button>
              );
            })}
          </CardContent>
        </Card>

        {/* Turn Scope & Adaptive Follow-ups */}
        <Card variant="default" className="border-border-default shadow-md">
          <CardHeader>
            <CardTitle className="text-sm">Questions & Follow-Up Scope</CardTitle>
            <CardDescription className="text-xs">
              Determine the length of the technical interview session.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-surface-300 mb-2">
                Number of Primary Questions
              </label>
              <div className="grid grid-cols-3 gap-2">
                {QUESTION_COUNT_OPTIONS.map((opt) => (
                  <button
                    key={opt.count}
                    type="button"
                    onClick={() => setMaxTurns(opt.count)}
                    disabled={isLoading}
                    className={`p-2.5 rounded-lg border text-center transition-all ${maxTurns === opt.count
                        ? "bg-primary/10 border-primary text-white"
                        : "bg-surface-950/40 border-border-subtle text-surface-400 hover:text-surface-200 hover:border-surface-600"
                      }`}
                  >
                    <div className="text-base font-bold font-mono">{opt.count}</div>
                    <div className="text-[10px] truncate">{opt.label}</div>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-surface-300 mb-1.5 flex items-center justify-between">
                <span>Max Adaptive Follow-Ups per Turn</span>
                <span className="font-mono text-primary font-bold">{maxFollowUps}</span>
              </label>
              <select
                value={maxFollowUps}
                onChange={(e) => setMaxFollowUps(Number(e.target.value))}
                disabled={isLoading}
                className="w-full px-3 py-2 rounded-lg text-xs bg-surface-950/80 border border-border-default text-white font-mono focus:border-primary focus:outline-none"
              >
                <option value={0}>0 — Strict single-turn (no follow-ups)</option>
                <option value={1}>1 — Single follow-up on contradictions</option>
                <option value={2}>2 — Standard adaptive probing (recommended)</option>
                <option value={3}>3 — Deep probing on disputed claims</option>
              </select>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Optional Customization */}
      <Card variant="default" className="border-border-default shadow-md">
        <CardHeader>
          <div className="flex items-center gap-2 mb-1">
            <Sparkles className="w-4 h-4 text-accent" />
            <CardTitle className="text-sm">Optional Tailoring</CardTitle>
          </div>
          <CardDescription className="text-xs">
            Direct the AI interviewer to probe a particular module, or specify your candidate identifier.
          </CardDescription>
        </CardHeader>
        <CardContent className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-1.5">
            <label htmlFor="initial-topic" className="block text-xs font-medium text-surface-300">
              Initial Focus Area / Module (Optional)
            </label>
            <div className="relative">
              <Hash className="w-3.5 h-3.5 text-surface-500 absolute left-3 top-3 pointer-events-none" />
              <input
                id="initial-topic"
                type="text"
                value={initialTopic}
                onChange={(e) => setInitialTopic(e.target.value)}
                disabled={isBusy}
                placeholder="e.g. Authentication, Vector Store, Cache"
                className="w-full pl-8 pr-3 py-2 rounded-lg text-xs bg-surface-950/80 border border-border-default text-white placeholder:text-surface-600 focus:border-primary focus:outline-none"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="candidate-id" className="block text-xs font-medium text-surface-300">
              Candidate Name or ID (Optional)
            </label>
            <div className="relative">
              <User className="w-3.5 h-3.5 text-surface-500 absolute left-3 top-3 pointer-events-none" />
              <input
                id="candidate-id"
                type="text"
                value={candidateId}
                onChange={(e) => setCandidateId(e.target.value)}
                disabled={isBusy}
                placeholder="e.g. dev_candidate or John Doe"
                className="w-full pl-8 pr-3 py-2 rounded-lg text-xs bg-surface-950/80 border border-border-default text-white placeholder:text-surface-600 focus:border-primary focus:outline-none"
              />
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Submission CTA */}
      <div className="flex items-center justify-between pt-2">
        <p className="text-xs text-surface-400">
          The AI interviewer will analyze codebase ASTs and formulate the initial question.
        </p>

        <Button
          type="submit"
          size="lg"
          isLoading={isBusy}
          disabled={isBusy}
          leftIcon={<Play className="w-4 h-4 fill-current" />}
        >
          {isBusy ? "Starting Session..." : "Begin Technical Interview"}
        </Button>
      </div>
    </form>
  );
};
