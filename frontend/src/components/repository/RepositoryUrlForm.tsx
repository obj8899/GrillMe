import React, { useState, useEffect } from "react";
import { GitBranch, Sparkles, AlertCircle, RefreshCw } from "lucide-react";
import { validateGithubUrl } from "@/utils/githubUrl";
import { Button } from "@/components/common/Button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/common/Card";

export interface RepositoryUrlFormProps {
  initialUrl?: string;
  onSubmit: (canonicalUrl: string, forceReindex: boolean) => void;
  isLoading: boolean;
  disabled?: boolean;
  serverError?: string | null;
  onClearError?: () => void;
}

const SAMPLE_REPOS = [
  { label: "tiangolo/fastapi", url: "https://github.com/tiangolo/fastapi" },
  { label: "pallets/flask", url: "https://github.com/pallets/flask" },
  { label: "octocat/hello-world", url: "https://github.com/octocat/hello-world" },
];

export const RepositoryUrlForm: React.FC<RepositoryUrlFormProps> = ({
  initialUrl = "",
  onSubmit,
  isLoading,
  disabled = false,
  serverError = null,
  onClearError,
}) => {
  const [url, setUrl] = useState(initialUrl);
  const [touched, setTouched] = useState(false);
  const [forceReindex, setForceReindex] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    if (initialUrl) {
      setUrl(initialUrl);
    }
  }, [initialUrl]);

  // Real-time client-side validation
  const handleUrlChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value;
    setUrl(val);
    if (serverError && onClearError) {
      onClearError();
    }
    if (touched) {
      if (!val.trim()) {
        setValidationError("Please enter a GitHub repository URL.");
      } else {
        const result = validateGithubUrl(val);
        setValidationError(result.isValid ? null : (result.error ?? "Invalid URL"));
      }
    }
  };

  const handleBlur = () => {
    setTouched(true);
    if (!url.trim()) {
      setValidationError("Please enter a GitHub repository URL.");
    } else {
      const result = validateGithubUrl(url);
      setValidationError(result.isValid ? null : (result.error ?? "Invalid URL"));
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setTouched(true);

    const result = validateGithubUrl(url);
    if (!result.isValid || !result.canonicalUrl) {
      setValidationError(result.error ?? "Invalid GitHub repository URL.");
      return;
    }

    setValidationError(null);
    onSubmit(result.canonicalUrl, forceReindex);
  };

  const handleSelectSample = (sampleUrl: string) => {
    setUrl(sampleUrl);
    setTouched(true);
    setValidationError(null);
    if (serverError && onClearError) {
      onClearError();
    }
  };

  const isFormValid = url.trim().length > 0 && !validationError;

  return (
    <Card variant="default" className="border-border-default shadow-lg shadow-black/40">
      <CardHeader>
        <div className="flex items-center gap-2 mb-1">
          <div className="p-1.5 rounded-md bg-primary/10 border border-primary/20 text-primary">
            <GitBranch className="w-4 h-4" />
          </div>
          <CardTitle>Submit Public GitHub Repository</CardTitle>
        </div>
        <CardDescription>
          GrillMe safely fetches code archives without executing repository code, parses syntax
          into AST chunks, and indexes structural context into ChromaDB.
        </CardDescription>
      </CardHeader>

      <CardContent>
        <form onSubmit={handleSubmit} className="space-y-5">
          <div className="space-y-2">
            <label
              htmlFor="repo-url-input"
              className="block text-xs font-medium text-surface-200"
            >
              GitHub Repository URL <span className="text-primary">*</span>
            </label>

            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-surface-400">
                <svg
                  className="w-4 h-4 fill-current"
                  viewBox="0 0 24 24"
                  aria-hidden="true"
                >
                  <path
                    fillRule="evenodd"
                    clipRule="evenodd"
                    d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                  />
                </svg>
              </div>

              <input
                id="repo-url-input"
                type="text"
                value={url}
                onChange={handleUrlChange}
                onBlur={handleBlur}
                disabled={disabled || isLoading}
                placeholder="https://github.com/owner/repository"
                autoComplete="off"
                spellCheck="false"
                aria-invalid={!!validationError}
                aria-describedby={validationError ? "repo-url-error" : undefined}
                className={`w-full pl-9 pr-3.5 py-2.5 rounded-lg text-sm bg-surface-950/80 border transition-all font-mono placeholder:text-surface-600 focus:outline-none focus:ring-2 ${
                  validationError
                    ? "border-red-500/80 text-red-200 focus:ring-red-500/30"
                    : "border-border-default text-white hover:border-surface-600 focus:border-primary focus:ring-primary/20"
                } ${disabled || isLoading ? "opacity-60 cursor-not-allowed" : ""}`}
              />
            </div>

            {validationError && (
              <div
                id="repo-url-error"
                role="alert"
                className="flex items-center gap-1.5 text-xs text-red-400 mt-1"
              >
                <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                <span>{validationError}</span>
              </div>
            )}
          </div>

          {/* Quick-fill sample repos */}
          <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-surface-400">
            <span className="flex items-center gap-1 text-surface-400">
              <Sparkles className="w-3.5 h-3.5 text-accent" />
              <span>Or try an open-source project:</span>
            </span>
            {SAMPLE_REPOS.map((sample) => (
              <button
                key={sample.label}
                type="button"
                onClick={() => handleSelectSample(sample.url)}
                disabled={disabled || isLoading}
                className="px-2 py-0.5 rounded text-[11px] font-mono bg-surface-800/80 hover:bg-surface-700/80 text-surface-300 hover:text-white border border-border-subtle transition-colors disabled:opacity-50"
              >
                {sample.label}
              </button>
            ))}
          </div>

          {/* Advanced re-index option */}
          <div className="flex items-center gap-2 pt-1">
            <input
              id="force-reindex-toggle"
              type="checkbox"
              checked={forceReindex}
              onChange={(e) => setForceReindex(e.target.checked)}
              disabled={disabled || isLoading}
              className="w-4 h-4 rounded border-border-default bg-surface-900 text-primary focus:ring-primary/30 focus:ring-offset-background cursor-pointer"
            />
            <label
              htmlFor="force-reindex-toggle"
              className="text-xs text-surface-400 hover:text-surface-200 cursor-pointer select-none"
            >
              Force re-index (clear any existing ChromaDB vectors for this repo)
            </label>
          </div>

          <div className="pt-2 flex justify-end">
            <Button
              type="submit"
              size="md"
              isLoading={isLoading}
              disabled={disabled || !isFormValid || isLoading}
              leftIcon={<RefreshCw className={`w-4 h-4 ${isLoading ? "animate-spin" : ""}`} />}
            >
              {isLoading ? "Analyzing Repository..." : "Analyze & Index Repository"}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
};

