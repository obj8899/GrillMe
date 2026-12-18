import React from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Database,
  Cpu,
  FileCode2,
  ShieldCheck,
  CheckCircle,
  GitBranch,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/common/Card";
import { Button } from "@/components/common/Button";
import { Badge } from "@/components/common/Badge";
import { CodeBlock } from "@/components/common/CodeBlock";

export const WelcomeOverviewPage: React.FC = () => {
  const sampleCitation = `// Ground-Truth Code Evidence (fastapi/params.py:12-28)
class Depends:
    def __init__(
        self,
        dependency: Optional[Callable[..., Any]] = None,
        *,
        use_cache: bool = True,
    ) -> None:
        self.dependency = dependency
        self.use_cache = use_cache`;

  return (
    <div className="space-y-12 max-w-5xl mx-auto py-6">
      {/* Hero Header */}
      <section className="text-center space-y-4">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-surface-900 border border-primary/30 text-xs font-mono text-accent">
          <ShieldCheck className="w-3.5 h-3.5 text-primary" />
          <span>Evidence-Based Technical Interviewer</span>
        </div>
        <h1 className="text-3xl sm:text-5xl font-extrabold text-white tracking-tight leading-tight">
          Grill Me on <span className="text-transparent bg-clip-text bg-gradient-to-r from-primary to-accent">My Own Codebase</span>
        </h1>
        <p className="text-base sm:text-lg text-surface-400 max-w-2xl mx-auto leading-relaxed">
          Ingest your public GitHub repository, index its AST structure with local RAG,
          and undergo an adaptive, evidence-grounded technical interview orchestrated by LangGraph.
        </p>

        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <Link to="/setup">
            <Button size="lg" rightIcon={<ArrowRight className="w-4 h-4" />}>
              Start Practice Session
            </Button>
          </Link>
          <a
            href="http://127.0.0.1:8000/docs"
            target="_blank"
            rel="noopener noreferrer"
          >
            <Button variant="outline" size="lg" leftIcon={<GitBranch className="w-4 h-4" />}>
              Interactive API Docs
            </Button>
          </a>
        </div>
      </section>

      {/* Architecture Highlights Grid */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <Card variant="default">
          <CardHeader>
            <div className="w-8 h-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center mb-2">
              <FileCode2 className="w-4 h-4 text-primary" />
            </div>
            <CardTitle>Syntax-Aware AST RAG</CardTitle>
            <CardDescription>
              Safe repository parsing with zero code execution. Structural chunking for Python and JS/TS.
            </CardDescription>
          </CardHeader>
          <CardContent className="text-xs text-surface-400 space-y-2">
            <div className="flex items-center gap-2">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
              <span>Local ONNX all-MiniLM-L6-v2 embeddings</span>
            </div>
            <div className="flex items-center gap-2">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
              <span>ChromaDB multi-tenant repository isolation</span>
            </div>
          </CardContent>
        </Card>

        <Card variant="default">
          <CardHeader>
            <div className="w-8 h-8 rounded-lg bg-accent/10 border border-accent/20 flex items-center justify-center mb-2">
              <Cpu className="w-4 h-4 text-accent" />
            </div>
            <CardTitle>LangGraph State Machine</CardTitle>
            <CardDescription>
              Human-in-the-loop interview flow with SQLite-backed pause/checkpoint/resume cycles.
            </CardDescription>
          </CardHeader>
          <CardContent className="text-xs text-surface-400 space-y-2">
            <div className="flex items-center gap-2">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
              <span>State persists across process restarts</span>
            </div>
            <div className="flex items-center gap-2">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
              <span>Adaptive follow-up probing on contradictions</span>
            </div>
          </CardContent>
        </Card>

        <Card variant="default">
          <CardHeader>
            <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center mb-2">
              <Database className="w-4 h-4 text-emerald-400" />
            </div>
            <CardTitle>Evidence-Based Scoring</CardTitle>
            <CardDescription>
              Fact-checking verifies candidate claims against real code to detect contradictions.
            </CardDescription>
          </CardHeader>
          <CardContent className="text-xs text-surface-400 space-y-2">
            <div className="flex items-center gap-2">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
              <span>4-verdict claim taxonomy with citations</span>
            </div>
            <div className="flex items-center gap-2">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
              <span>Comprehensive post-interview scorecards</span>
            </div>
          </CardContent>
        </Card>
      </section>

      {/* Code Grounding Demo Showcase */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">How Code Evidence Works</h2>
            <p className="text-xs text-surface-400">
              Candidate answers are decomposed into technical claims and corroborated against indexed source chunks.
            </p>
          </div>
          <Badge variant="success" size="sm" dot>
            Verified Corroborated
          </Badge>
        </div>

        <CodeBlock
          code={sampleCitation}
          language="python"
          filePath="fastapi/params.py"
          startLine={12}
          showLineNumbers
        />
      </section>
    </div>
  );
};

