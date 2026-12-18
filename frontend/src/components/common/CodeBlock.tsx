import React, { useState } from "react";
import { clsx } from "clsx";
import { Check, Copy } from "lucide-react";
import Prism from "prismjs";
import "prismjs/components/prism-python";
import "prismjs/components/prism-javascript";
import "prismjs/components/prism-typescript";
import "prismjs/components/prism-json";
import "prismjs/components/prism-bash";
import "prismjs/components/prism-markdown";

export interface CodeBlockProps extends React.HTMLAttributes<HTMLDivElement> {
  code: string;
  language?: string;
  filePath?: string;
  startLine?: number | null;
  showLineNumbers?: boolean;
}

export const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  language = "typescript",
  filePath,
  startLine,
  showLineNumbers = false,
  className,
  ...props
}) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback
    }
  };

  const cleanCode = code.trim();
  const grammar = Prism.languages[language] || Prism.languages.javascript || Prism.languages.plain;
  const highlighted = Prism.highlight(cleanCode, grammar, language);

  const lines = cleanCode.split("\n");

  return (
    <div
      className={clsx(
        "rounded-lg overflow-hidden border border-border-default bg-[#0D1117] text-surface-200 text-xs font-mono shadow-sm",
        className
      )}
      {...props}
    >
      <div className="flex items-center justify-between px-3.5 py-2 bg-surface-900/90 border-b border-border-subtle">
        <div className="flex items-center gap-2 overflow-hidden">
          {filePath ? (
            <span className="truncate text-surface-300 font-medium" title={filePath}>
              {filePath}
              {startLine !== undefined && startLine !== null && (
                <span className="text-surface-500 ml-1">:{startLine}</span>
              )}
            </span>
          ) : (
            <span className="text-surface-400 uppercase text-[10px] tracking-wider font-semibold">
              {language}
            </span>
          )}
        </div>
        <button
          onClick={handleCopy}
          type="button"
          aria-label={copied ? "Copied code" : "Copy code"}
          className="p-1 rounded text-surface-400 hover:text-white hover:bg-surface-800 transition-colors inline-flex items-center gap-1 text-[11px]"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-emerald-400">Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <div className="p-3.5 overflow-x-auto leading-relaxed">
        {showLineNumbers ? (
          <div className="table w-full">
            {lines.map((line, idx) => {
              const lineNum = (startLine ?? 1) + idx;
              return (
                <div key={idx} className="table-row">
                  <span className="table-cell select-none pr-4 text-surface-600 text-right w-8">
                    {lineNum}
                  </span>
                  <span
                    className="table-cell"
                    dangerouslySetInnerHTML={{
                      __html: Prism.highlight(line, grammar, language) || "&nbsp;",
                    }}
                  />
                </div>
              );
            })}
          </div>
        ) : (
          <pre tabIndex={0} className="focus:outline-none">
            <code
              className={`language-${language}`}
              dangerouslySetInnerHTML={{ __html: highlighted }}
            />
          </pre>
        )}
      </div>
    </div>
  );
};

