import React, { useState, useEffect, useRef } from "react";
import { clsx } from "clsx";
import { Send, AlertCircle, CornerDownLeft, Sparkles, Terminal } from "lucide-react";
import { Button } from "@/components/common/Button";

export interface AnswerComposerProps {
  onSubmit: (answer: string) => Promise<void>;
  isSubmitting: boolean;
  disabled?: boolean;
  error?: string | null;
  placeholder?: string;
  className?: string;
}

const MAX_CHARACTERS = 20000;
const WARN_CHARACTERS = 18000;

export const AnswerComposer: React.FC<AnswerComposerProps> = ({
  onSubmit,
  isSubmitting,
  disabled = false,
  error: externalError,
  placeholder,
  className,
}) => {
  const [answer, setAnswer] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Synchronize external error if passed
  useEffect(() => {
    if (externalError) {
      setLocalError(externalError);
    }
  }, [externalError]);

  const charCount = answer.length;
  const isOverLimit = charCount > MAX_CHARACTERS;
  const isNearLimit = charCount >= WARN_CHARACTERS && !isOverLimit;
  const canSubmit = !disabled && !isSubmitting && answer.trim().length > 0 && !isOverLimit;

  const handleSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!canSubmit) return;

    setLocalError(null);
    try {
      await onSubmit(answer.trim());
      // On success, clear the composer text
      setAnswer("");
    } catch (err) {
      // Keep answer intact in textarea so candidate doesn't lose work!
      const message =
        err instanceof Error
          ? err.message
          : "Failed to submit answer. Your draft has been preserved. Please try again.";
      setLocalError(message);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Ctrl+Enter or Cmd+Enter to submit
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (canSubmit) {
        handleSubmit();
      }
    }
  };

  const defaultPlaceholder =
    "Draft your technical explanation here...\n\n" +
    "• Detail your design choices, trade-offs, and architecture.\n" +
    "• Reference relevant files, functions, or libraries.\n" +
    "• Mention edge cases, error handling, or performance characteristics.\n\n" +
    "Press Ctrl+Enter to submit.";

  return (
    <form
      onSubmit={handleSubmit}
      className={clsx(
        "rounded-xl border border-border-default bg-surface-900/80 shadow-lg p-4 transition-all duration-200 focus-within:border-primary/50 focus-within:ring-1 focus-within:ring-primary/20",
        disabled && "opacity-60 cursor-not-allowed",
        className
      )}
      aria-label="Interview Answer Composer"
    >
      <div className="flex items-center justify-between pb-2 mb-2 border-b border-border-subtle/70 text-xs">
        <label
          htmlFor="candidate-answer-input"
          className="font-medium text-surface-300 flex items-center gap-1.5"
        >
          <Terminal className="w-3.5 h-3.5 text-primary" />
          <span>Your Technical Response</span>
        </label>

        <span className="text-surface-500 hidden sm:inline-flex items-center gap-1">
          <kbd className="px-1.5 py-0.5 rounded bg-surface-800 text-[10px] text-surface-400 border border-border-subtle font-mono">
            Ctrl
          </kbd>
          <span>+</span>
          <kbd className="px-1.5 py-0.5 rounded bg-surface-800 text-[10px] text-surface-400 border border-border-subtle font-mono">
            Enter
          </kbd>
          <span className="ml-1">to submit</span>
        </span>
      </div>

      {localError && (
        <div
          role="alert"
          className="mb-3 p-3 rounded-lg bg-red-500/10 border border-red-500/25 text-red-300 text-xs flex items-start gap-2"
        >
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
          <div className="leading-relaxed flex-1">
            <span className="font-semibold">Submission Error:</span> {localError}
          </div>
        </div>
      )}

      <div className="relative">
        <textarea
          ref={textareaRef}
          id="candidate-answer-input"
          value={answer}
          onChange={(e) => {
            setAnswer(e.target.value);
            if (localError) setLocalError(null);
          }}
          onKeyDown={handleKeyDown}
          disabled={disabled || isSubmitting}
          rows={7}
          placeholder={placeholder || defaultPlaceholder}
          aria-label="Your technical response to the current question"
          className={clsx(
            "w-full rounded-lg bg-surface-950/80 text-surface-100 placeholder:text-surface-600 border border-border-subtle px-3.5 py-3 text-sm font-sans leading-relaxed resize-y focus:outline-none focus:border-primary/60 transition-colors",
            isOverLimit && "border-red-500/50 focus:border-red-500",
            disabled && "cursor-not-allowed opacity-75"
          )}
        />
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 pt-2">
        <div className="flex items-center gap-3">
          <span
            className={clsx(
              "text-xs font-mono tabular-nums",
              isOverLimit
                ? "text-red-400 font-semibold"
                : isNearLimit
                ? "text-amber-400"
                : "text-surface-500"
            )}
          >
            {charCount.toLocaleString()} / {MAX_CHARACTERS.toLocaleString()} characters
          </span>

          {isOverLimit && (
            <span className="text-xs text-red-400 flex items-center gap-1">
              <AlertCircle className="w-3.5 h-3.5" />
              Exceeds maximum character limit
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {answer.length > 0 && !isSubmitting && (
            <button
              type="button"
              onClick={() => {
                if (window.confirm("Are you sure you want to discard your draft response?")) {
                  setAnswer("");
                  setLocalError(null);
                }
              }}
              className="text-xs text-surface-500 hover:text-surface-300 px-2 py-1 transition-colors"
            >
              Clear Draft
            </button>
          )}

          <Button
            type="submit"
            variant="primary"
            size="md"
            isLoading={isSubmitting}
            disabled={!canSubmit}
            leftIcon={isSubmitting ? <Sparkles className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
            rightIcon={!isSubmitting ? <CornerDownLeft className="w-3.5 h-3.5 opacity-60" /> : undefined}
          >
            {isSubmitting ? "Evaluating Answer..." : "Submit Answer"}
          </Button>
        </div>
      </div>
    </form>
  );
};

