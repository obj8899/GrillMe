"""Evaluator abstraction, deterministic fact-checking logic, and mock evaluators for GrillMe."""

import logging
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    ClaimVerification,
    DimensionScore,
    DiscrepancyReport,
    DiscrepancySeverity,
    EnhancedEvaluationResult,
    EvaluationConfidence,
    EvaluationDimensions,
    EvaluationMode,
    EvidenceBasis,
    EvidenceCitation,
    ExtractedClaim,
    SemanticReviewReason,
)
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
    infer_question_dimension_policy,
)
from backend.app.rag.evidence_selection import (
    is_doc_file,
    is_import_only_chunk,
)

if TYPE_CHECKING:
    from backend.app.rag.embeddings.base import BaseEmbeddingProvider

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# General Knowledge & Deterministic Pattern Registries
# ---------------------------------------------------------------------------
# Standard concepts that represent industry-standard engineering knowledge
# and should not be penalized or flagged as ungrounded when repository code
# does not explicitly define them.
GENERAL_KNOWLEDGE_TERMS: set[str] = {
    "http",
    "https",
    "rest",
    "restful",
    "acid",
    "wal",
    "write-ahead logging",
    "crud",
    "json",
    "jwt",
    "oauth",
    "dry",
    "solid",
    "mvc",
    "singleton",
    "factory",
    "dependency injection",
    "o(1)",
    "o(n)",
    "o(log n)",
    "o(n log n)",
    "b-tree",
    "hash table",
    "status code",
    "404",
    "200",
    "500",
}

# Known architectural contrasts used for deterministic contradiction checks in tests.
# Maps asserted technology/behavior -> contradicting keywords in repository code.
KNOWN_CONTRADICTIONS: dict[str, dict[str, str]] = {
    "redis": {
        "sqlite": "uses local SQLite for persistence rather than an external Redis store",
        "postgres": "uses PostgreSQL persistence rather than an external Redis store",
        "postgresql": "uses PostgreSQL persistence rather than an external Redis store",
        "for update skip locked": "uses PostgreSQL SKIP LOCKED queues rather than Redis",
        "chroma": "uses ChromaDB rather than Redis",
    },
    "kafka": {
        "postgres": "uses PostgreSQL row queues rather than Kafka",
        "postgresql": "uses PostgreSQL row queues rather than Kafka",
        "for update skip locked": "uses PostgreSQL SKIP LOCKED queues rather than Kafka",
        "sqlite": "uses local SQLite persistence rather than Kafka",
        "chroma": "uses ChromaDB rather than Kafka",
    },
    "rabbitmq": {
        "postgres": "uses PostgreSQL rather than RabbitMQ",
        "sqlite": "uses SQLite rather than RabbitMQ",
    },
    "graphql": {
        "fastapi": "exposes REST/HTTP endpoints via FastAPI rather than GraphQL",
        "express": "exposes REST/HTTP endpoints via Express rather than GraphQL",
    },
    "mongodb": {
        "sqlite": "uses SQLite rather than MongoDB",
        "postgres": "uses PostgreSQL rather than MongoDB",
    },
    "milvus": {
        "chroma": "uses local embedded ChromaDB rather than an external Milvus cluster",
    },
    "pinecone": {
        "chroma": "uses local embedded ChromaDB rather than cloud Pinecone",
    },
    "postgres": {
        "sqlite": "uses SQLite with WAL journal mode rather than PostgreSQL",
    },
    "synchronous": {
        "async": "uses coroutines (async/await) rather than synchronous blocking calls",
    },
    "no persistent": {
        "sqlite": "persists interview checkpoints in SQLite rather than keeping state only in RAM",
        "postgres": "persists data in PostgreSQL rather than keeping state purely in RAM",
    },
    "no persistence": {
        "sqlite": "persists interview checkpoints in SQLite rather than having no persistence",
        "postgres": "persists data in PostgreSQL rather than having no persistence",
    },
    "no conversation storage": {
        "sqlite": "stores conversation state in SQLite rather than lacking storage",
    },
    "only in ram": {
        "sqlite": "persists state via SQLite rather than holding state only in RAM",
    },
    "in-memory only": {
        "sqlite": "persists state via SQLite rather than running in-memory only",
    },
    "as sql tables": {
        "chroma": "stores embeddings inside ChromaDB vector collections rather than SQL tables",
    },
    "sql tables": {
        "chroma": "uses ChromaDB vector collections rather than storing HTTP routes in SQL tables",
    },
}


_HYPOTHETICAL_Q_RE = re.compile(
    r"\b(?:suppose|imagine|what if|hypothetical(?:ly)?|"
    r"if you (?:were to|had to|scaled|migrated|switched)|"
    r"how would you (?:scale|adapt|evolve|migrate|handle))\b",
    re.IGNORECASE,
)
_NEGATED_OR_CONDITIONAL_TECH_RE = re.compile(
    r"\b(?:not|rather than|instead of|without|avoid|avoided|unlike|over|"
    r"could|would|might|migrate|migrating|switch|switching|replace|replacing|add|future)\b",
    re.IGNORECASE,
)
_EQUIVALENT_TERM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "vector",
            "vectors",
            "embedding",
            "embeddings",
            "chromadb",
            "chroma",
            "semantic",
            "retriever",
            "retrieval",
            "similarity",
        }
    ),
    frozenset(
        {
            "sqlite",
            "sqlite3",
            "sqlitesaver",
            "database",
            "persistence",
            "persist",
            "checkpoint",
            "checkpointer",
            "checkpoints",
            "storage",
        }
    ),
    frozenset(
        {
            "langgraph",
            "orchestrator",
            "orchestration",
            "workflow",
            "graph",
            "pipeline",
            "state",
            "transition",
            "transitions",
        }
    ),
    frozenset(
        {
            "fastapi",
            "api",
            "endpoint",
            "endpoints",
            "route",
            "routes",
            "router",
            "http",
            "request",
            "response",
        }
    ),
    frozenset(
        {
            "purpose",
            "problem",
            "motivation",
            "goal",
            "goals",
            "value",
            "user",
            "users",
            "developer",
            "developers",
            "audience",
            "approach",
            "why",
        }
    ),
    frozenset(
        {
            "error",
            "errors",
            "exception",
            "exceptions",
            "retry",
            "retries",
            "timeout",
            "timeouts",
            "fallback",
            "failure",
            "failures",
            "invalid",
        }
    ),
    frozenset(
        {
            "trade",
            "tradeoff",
            "tradeoffs",
            "decision",
            "decisions",
            "rationale",
            "because",
            "cloud",
            "local",
            "embedded",
            "cluster",
            "clusters",
            "setup",
        }
    ),
    frozenset(
        {
            "telemetry",
            "metrics",
            "tracing",
            "prometheus",
            "opentelemetry",
            "monitoring",
            "logging",
            "rate",
            "limit",
            "limits",
            "endpoint",
            "endpoints",
        }
    ),
)
_UNCERTAINTY_RE = re.compile(
    r"\b(?:don't know|do not know|not sure|unsure|cannot recall|can't recall|"
    r"no idea|pass)\b",
    re.IGNORECASE,
)
_CLAUSE_UNCERTAINTY_RE = re.compile(
    r"^\s*(?:honestly\s+)?(?:i(?:'m| am)?\s+)?(?:don't know|do not know|"
    r"not (?:completely\s+)?sure|unsure|cannot recall|can't recall|have no idea)\b",
    re.IGNORECASE,
)
_SELF_CORRECTION_RETRACT_RE = re.compile(
    r"^\s*(?:i\s+)?(?:previously|earlier)\s+(?:said|mentioned|thought|claimed|stated)\b",
    re.IGNORECASE,
)
_SELF_CORRECTION_REPLACE_RE = re.compile(
    r"^\s*(?:i meant|to clarify|actually|correction)\b",
    re.IGNORECASE,
)
_CLAUSE_HYPOTHETICAL_RE = re.compile(
    r"\b(?:if we|if you|suppose|imagine|what if|hypothetical(?:ly)?|in the future|"
    r"could introduce|could migrate|could switch|could use|would use|"
    r"might add|might introduce)\b",
    re.IGNORECASE,
)
_EXCLUSIVITY_ASSERTION_RE = re.compile(
    r"\b(?:exclusively|only in|only uses?|solely|all records|primary database|"
    r"for db|for all|all session|instead of relational|rather than (?:postgresql|postgres|sqlite)|"
    r"no persistent|no persistence|only in ram|in-memory only)\b",
    re.IGNORECASE,
)
_ENV_LOCAL_RE = re.compile(
    r"\b(?:local(?:ly)?|local dev(?:elopment)?|for tests?|unit tests?|dev config|"
    r"development)\b",
    re.IGNORECASE,
)
_ENV_PROD_RE = re.compile(r"\b(?:prod(?:uction)?|deployed|live cluster)\b", re.IGNORECASE)
_CACHE_ROLE_RE = re.compile(
    r"\b(?:cach\w*|ttl|hold\w*|ephemeral|short[- ]lived|hot[- ]sku|rate[- ]limit\w*|"
    r"session lock|locks?)\b",
    re.IGNORECASE,
)
_EVENT_ROLE_RE = re.compile(
    r"\b(?:event\w*|stream\w*|publish\w*|topic\w*|consumer\w*|async\w*|"
    r"notification\w*|pub/sub|message broker)\b",
    re.IGNORECASE,
)
_DB_ROLE_RE = re.compile(
    r"\b(?:persist\w*|ledger\w*|order records?|canonical|checkpoint\w*|primary database|"
    r"relational|stored? in|for db|storage)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_SINGLE_OVERLAP_TERMS = frozenset(
    {
        "coordinate",
        "coordinates",
        "process",
        "processes",
        "processing",
        "buffer",
        "buffers",
        "transform",
        "transforms",
        "transformation",
        "transformations",
        "render",
        "renders",
        "update",
        "updates",
        "manage",
        "manages",
        "check",
        "checks",
        "store",
        "stores",
        "scale",
        "scales",
        "pipeline",
        "flow",
        "state",
        "service",
        "layer",
        "data",
        "access",
        "track",
        "tracks",
    }
)
_MOTIVATION_CLAIM_RE = re.compile(
    r"\b(?:i chose|we chose|we designed|we avoided|we wanted|i considered|"
    r"primarily to|more important than|motivation|led (?:us|me) to|our goal was|"
    r"my goal was|prioritized)\b",
    re.IGNORECASE,
)
_BENCHMARK_CLAIM_RE = re.compile(
    r"\b(?:\d[\d,]*(?:\.\d+)?\s*(?:ms|milliseconds?|sec|seconds?|rps|qps|tps|k|m|%|percent|x)\b|"
    r"\d[\d,]*(?:\.\d+)?\s*(?:webhooks?|requests?|events?|jobs?|messages?|tasks?|ops?|queries?)"
    r"\s*/\s*(?:s|sec|second|min|minute)\b|"
    r"\d+(?:\.\d+)?%\s*(?:sla|uptime|availability|accuracy|faster|slower|reduction|improvement|savings?)\b|"
    r"\d[\d,]*\s+concurrent\s+(?:users?|requests?|connections?|workers?|tasks?|jobs?)\b|"
    r"(?:p50|p95|p99)\s*(?:latency)?\s*(?:under|below|of|<|<=)?\s*\d+|"
    r"(?:one|two|three|five|ten|hundred)\s+(?:thousand|million|billion)\b|"
    r"millions of|thousands of requests|sub-millisecond|zero downtime|five nines)\b",
    re.IGNORECASE,
)
_PERF_SLA_METRIC_RE = re.compile(
    r"(?:\b\d[\d,]*(?:\.\d+)?\s*(?:webhooks?|requests?|events?|jobs?|messages?|tasks?|ops?|queries?)"
    r"\s*/\s*(?:s|sec|second|min|minute)\b|"
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:rps|qps|tps)\b|"
    r"\b\d+(?:\.\d+)?%\s*(?:sla|uptime|availability|accuracy|faster|slower|reduction|improvement|savings?)\b|"
    r"\b\d+(?:\.\d+)?x\s*(?:faster|slower|throughput|speedup|improvement)\b|"
    r"\b\d[\d,]*\s+concurrent\s+(?:users?|requests?|connections?|workers?|tasks?|jobs?)\b|"
    r"\b(?:p50|p95|p99)\s*(?:latency)?\s*(?:under|below|of|<|<=)?\s*\d+|"
    r"\b(?:sub-millisecond|zero downtime|five nines)\b|"
    r"\b(?:throughput|latency|uptime|sla|availability|cost savings?|accuracy)\b[^.;]{0,40}\b\d)",
    re.IGNORECASE,
)
_CONFIG_CONST_CONTEXT_RE = re.compile(
    r"\b(?:timeout|abortsignal\.timeout|retries?|max_retries|retry_count|batch_size|"
    r"top_k|port|ttl|delay|backoff|interval|limit|max_tokens|max_turns|pool_size|"
    r"window|threshold|version|http\s*\d{3}|sha-?256|hmac-?sha-?256)\b",
    re.IGNORECASE,
)
_METRIC_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?%?")


def has_unverified_performance_metric(text: str) -> bool:
    """Return True if text asserts measured performance, throughput, latency, SLA, or capacity.

    Configuration constants (timeouts, retry counts, batch sizes, HTTP status codes, SHA-256)
    are NOT flagged when no throughput/latency/SLA/capacity claim is present.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _PERF_SLA_METRIC_RE.search(cleaned):
        return True
    if _CONFIG_CONST_CONTEXT_RE.search(cleaned):
        return False
    return bool(_BENCHMARK_CLAIM_RE.search(cleaned))


def is_metric_literally_in_chunks(
    claim_text: str,
    context_chunks: Sequence["ContextChunkRef"],
    *,
    require_doc_or_benchmark_for_perf: bool = True,
) -> bool:
    """Return True only when a claimed metric literal actually appears in supporting evidence.

    For throughput/SLA/availability claims, an executable code snippet without the literal
    benchmark figure (or without a benchmark/documentation artifact) cannot verify the claim.
    """
    numbers = [
        m.group(0).strip()
        for m in _METRIC_NUMBER_RE.finditer(claim_text or "")
        if len(re.sub(r"\D", "", m.group(0))) >= 2 or "%" in m.group(0)
    ]
    if not numbers:
        return False
    is_perf_sla = bool(_PERF_SLA_METRIC_RE.search(claim_text or ""))
    for chunk in context_chunks:
        fp_low = (chunk.file_path or "").replace("\\", "/").lower()
        content_low = (chunk.content or "").lower()
        if require_doc_or_benchmark_for_perf and is_perf_sla:
            is_bench_or_doc = is_doc_file(fp_low) or any(
                k in fp_low for k in ("bench", "perf", "loadtest", "sla", "metric", "report")
            )
            if not is_bench_or_doc:
                continue
        if all(num.lower() in content_low for num in numbers):
            return True
    return False


def split_performance_metric_clauses(sentence: str) -> list[str]:
    """Split compound sentences combining an implementation claim with a performance/SLA claim."""
    cleaned = (sentence or "").strip()
    if not cleaned or not has_unverified_performance_metric(cleaned):
        return [cleaned] if cleaned else []

    # Try splitting on ' and ' / ', and ' / ', with ' when one side is a metric claim
    parts = re.split(r"(?:,\s+and\s+|\s+and\s+|,\s+with\s+)", cleaned, flags=re.IGNORECASE)
    if len(parts) < 2:
        return [cleaned]

    grouped: list[str] = []
    for raw_part in parts:
        part = raw_part.strip(" ,;")
        if not part:
            continue
        part_is_metric = has_unverified_performance_metric(part)
        if not grouped:
            grouped.append(part)
            continue
        prev_is_metric = has_unverified_performance_metric(grouped[-1])
        # Keep adjacent non-metric fragments together; split only at metric/non-metric boundary
        if prev_is_metric == part_is_metric:
            grouped[-1] = f"{grouped[-1]} and {part}"
        else:
            grouped.append(part)

    if len(grouped) >= 2 and all(len(g.split()) >= 2 for g in grouped):
        return grouped
    return [cleaned]


_UNVERIFIED_INFRA_CLAIM_RE = re.compile(
    r"\b(?:trained our own (?:language )?model|multi-?region|multiple (?:cloud )?regions|"
    r"five cloud regions|global kubernetes|across \d+ regions)\b",
    re.IGNORECASE,
)
_GENERIC_IMPL_TOKENS = frozenset(
    {
        "software",
        "engineer",
        "engineers",
        "interview",
        "interviews",
        "candidate",
        "candidates",
        "practice",
        "manual",
        "setup",
        "mock",
        "coding",
        "codebase",
        "developer",
        "developers",
        "helps",
        "tool",
        "tools",
        "work",
        "fast",
        "service",
        "backend",
        "frontend",
    }
)
_HEDGING_UNCERTAINTY_RE = re.compile(
    r"\b(?:maybe|probably|i think|guess|not completely sure|not sure|unsure|"
    r"haven't measured|have not measured|would need to (?:check|inspect)|"
    r"cannot recall|can't recall|only remember|there was another|right\?)\b",
    re.IGNORECASE,
)
_INCOMPLETE_RECALL_RE = re.compile(
    r"\b(?:forgot|cannot recall|can't recall|only remember|there was another|"
    r"would need to (?:check|inspect)|haven't (?:measured|checked))\b",
    re.IGNORECASE,
)
_FUNCTION_GLUE_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "for",
        "of",
        "in",
        "on",
        "by",
        "with",
        "from",
        "into",
        "through",
        "between",
        "during",
        "before",
        "after",
        "via",
        "without",
        "that",
        "which",
        "who",
        "when",
        "where",
        "while",
        "because",
        "since",
        "so",
        "instead",
        "only",
        "it",
        "they",
        "we",
        "this",
        "these",
        "those",
        "our",
        "its",
    }
)
_PREDICATE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|do|does|did|can|could|will|would|"
    r"uses?|using|stored?|storing|runs?|running|validates?|validating|helps?|"
    r"solves?|solving|reads?|writes?|persists?|persisting|raises?|connects?|"
    r"polls?|sends?|keeps?|avoids?|prevents?|allows?|ensures?|reduces?|built|"
    r"evaluates?|verifies?|retrieves?|passes?|delegates?|invokes?|manages?|"
    r"generates?|renders?|compiles?|enforces?|depends?|gives?|coordinates?|"
    r"automates?|integrates?|provides?|serves?|transforms?|takes?|lacks?|"
    r"simplifies?|supports?|implements?|exposes?|issues?|maintains?|separates?|"
    r"structures?|computes?|creates?|updates?|deletes?|fetches?|parses?)\b",
    re.IGNORECASE,
)
_MOTIVATION_INTENT_PREFIX_RE = re.compile(
    r"\b(?:helps?|solves?|designed to|built to|aims to|allows users|lets users)\b",
    re.IGNORECASE,
)
_BEHAVIORAL_VERB_RE = re.compile(
    r"\b(?:stores?|retrieves?|writes?|reads?|saves?|persists?|validates?|"
    r"processes?|evaluates?|filters?|computes?|calculates?|executes?|handles?|"
    r"interacts?|orchestrates?|raises?|returns?|separates?|routes?|ranks?)\b",
    re.IGNORECASE,
)
_FILLER_LEADIN_RE = re.compile(
    r"^(?:for this one(?: also)?|well|basically|actually|so|okay|ok|sure|honestly|"
    r"in addition|to add to that|also|as for this|let me explain|give me a second|"
    r"one second|hold on|thank you|thanks|coming to (?:your|the) question|"
    r"as i mentioned(?: earlier)?|as mentioned earlier|i think|in my opinion|"
    r"to be honest|so yeah|yeah|right|alright|moving on|next question)\s*[,.:!-]*$",
    re.IGNORECASE,
)
_CONVERSATIONAL_PREFIX_RE = re.compile(
    r"^(?:let me explain|as i mentioned(?: earlier)?|as mentioned earlier|"
    r"give me a second|for this one(?: also)?|coming to (?:your|the) question|"
    r"in my opinion|to be honest|basically|honestly|well|okay|ok|sure|thank you)\s*[,:-]+\s*",
    re.IGNORECASE,
)
_CONCISE_TECH_TERMS = frozenset(
    {
        "sqlite",
        "redis",
        "postgres",
        "postgresql",
        "ollama",
        "jwt",
        "oauth",
        "http",
        "https",
        "rest",
        "grpc",
        "graphql",
        "async",
        "retries",
        "retry",
        "cache",
        "caches",
        "caching",
        "timeout",
        "timeouts",
        "worker",
        "workers",
        "queue",
        "queues",
        "webhook",
        "webhooks",
        "docker",
        "fastapi",
        "supabase",
        "chromadb",
        "chroma",
        "onnx",
        "langgraph",
        "kafka",
        "rabbitmq",
        "lock",
        "locks",
        "hmac",
        "sha256",
        "tls",
        "ssl",
        "cors",
        "csrf",
        "sql",
    }
)


def is_conversational_filler(text: str) -> bool:
    """Return True if text is standalone conversational filler without technical substance."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return True
    if _FILLER_LEADIN_RE.match(cleaned):
        return True
    # Strip leading conversational opener and see if any technical substance remains
    stripped = _CONVERSATIONAL_PREFIX_RE.sub("", cleaned).strip(" ,.:!-")
    if not stripped:
        return True
    tokens = re.findall(r"[a-zA-Z0-9_./:-]+", stripped.lower())
    if not tokens:
        return True
    has_tech = any(
        t in _CONCISE_TECH_TERMS or "." in t or "/" in t or "_" in t or t in GENERAL_KNOWLEDGE_TERMS
        for t in tokens
    )
    if has_tech:
        return False
    # Non-technical short social/meta phrases like "let me think about this"
    filler_words = {
        "for",
        "this",
        "one",
        "also",
        "let",
        "me",
        "explain",
        "think",
        "about",
        "that",
        "give",
        "a",
        "second",
        "minute",
        "moment",
        "as",
        "i",
        "mentioned",
        "earlier",
        "coming",
        "to",
        "your",
        "the",
        "question",
        "in",
        "my",
        "opinion",
        "basically",
        "actually",
        "well",
        "okay",
        "ok",
        "thank",
        "you",
        "thanks",
        "yes",
        "no",
        "yeah",
        "sure",
        "um",
        "uh",
        "so",
        "and",
        "it",
        "is",
    }
    return all(t in filler_words for t in tokens)


_GENERIC_FILENAMES = frozenset(
    {
        "route",
        "index",
        "page",
        "layout",
        "main",
        "client",
        "server",
        "app",
        "types",
        "schemas",
        "models",
        "config",
        "utils",
        "init",
        "__init__",
    }
)
_MATCH_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "allows",
        "application",
        "approach",
        "architecture",
        "because",
        "before",
        "between",
        "component",
        "components",
        "could",
        "data",
        "design",
        "designed",
        "each",
        "every",
        "feature",
        "features",
        "from",
        "handle",
        "handles",
        "however",
        "implementation",
        "into",
        "layer",
        "logic",
        "make",
        "makes",
        "mode",
        "module",
        "modules",
        "more",
        "next",
        "only",
        "other",
        "over",
        "primarily",
        "project",
        "provide",
        "provides",
        "responsible",
        "responsibilities",
        "separate",
        "separation",
        "should",
        "since",
        "some",
        "system",
        "that",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "used",
        "user",
        "users",
        "uses",
        "using",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "without",
        "would",
    }
)


def _extract_q_text(question: str | GeneratedQuestion) -> str:
    if isinstance(question, GeneratedQuestion):
        return question.question_text
    return str(question or "")


def _is_pure_uncertainty(answer_lower: str) -> bool:
    if not _UNCERTAINTY_RE.search(answer_lower):
        return False
    tokens = [
        t
        for t in re.findall(r"[a-z0-9_]{3,}", answer_lower)
        if t
        not in {
            "don",
            "dont",
            "not",
            "know",
            "sure",
            "unsure",
            "cannot",
            "recall",
            "pass",
            "the",
            "and",
            "how",
            "this",
            "that",
        }
    ]
    return len(tokens) < 8


_SHORT_ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "not",
        "but",
        "can",
        "are",
        "was",
        "has",
        "had",
        "our",
        "use",
        "via",
        "how",
        "why",
        "who",
        "all",
        "its",
    }
)


def _meaningful_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in re.findall(r"[a-z0-9_]{3,}", (text or "").lower()):
        if len(tok) == 3 and tok in _SHORT_ENGLISH_STOPWORDS:
            continue
        if tok in _MATCH_STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


_TRADEOFF_REASONING_RE = re.compile(
    r"\b(?:would increase|would reduce|trade[- ]?off|latency|api costs?|overhead|"
    r"scalability|maintainability|testability|privacy|offline|inconsistent)\b",
    re.IGNORECASE,
)


def _token_stem_matches_blob(tok: str, blob: str, blob_tokens: set[str]) -> bool:
    """Check whether token or its singular/verb root appears on word boundaries."""
    if "/" in tok or "." in tok:
        return tok in blob
    if tok in blob_tokens:
        return True
    stems: list[str] = []
    if tok.endswith("ies") and len(tok) > 5:
        stems.append(tok[:-3] + "y")
    if tok.endswith(("ing", "ers", "ies")) and len(tok) > 6:
        stems.append(tok[:-3])
    if tok.endswith("es") and len(tok) > 5:
        stems.append(tok[:-2])
    if tok.endswith("s") and len(tok) > 4:
        stems.append(tok[:-1])
    for stem in stems:
        if stem in blob_tokens or any(
            bt.startswith(stem) and abs(len(bt) - len(stem)) <= 3 for bt in blob_tokens
        ):
            return True
    for grp in _EQUIVALENT_TERM_GROUPS:
        if tok in grp and (grp & blob_tokens):
            return True
    return False


def _has_general_knowledge_term(text_lower: str) -> bool:
    for term in GENERAL_KNOWLEDGE_TERMS:
        if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", text_lower):
            return True
    return False


def _strip_comments_and_docstrings(code: str) -> str:
    """Strip comments and docstrings so generic prose alone cannot prove runtime logic."""
    stripped = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', " ", code)
    stripped = re.sub(r"/\*[\s\S]*?\*/", " ", stripped)
    lines = [ln for ln in stripped.splitlines() if not ln.lstrip().startswith(("#", "//"))]
    return "\n".join(lines)


def _question_targets_miss_answer(question_text: str, answer_lower: str) -> bool:
    """Return True when the question probes specific module/symbol targets omitted in the answer."""
    quoted_targets = re.findall(r"`([A-Za-z_][A-Za-z0-9_./-]*)`", question_text or "")
    specific_targets: list[str] = []
    for qt in quoted_targets:
        qt_low = qt.lower().strip("/")
        if not qt_low or qt_low.endswith((".md", ".txt", ".rst")):
            continue
        if "/" in qt_low or "." in qt_low or "_" in qt_low or any(c.isupper() for c in qt[1:]):
            specific_targets.append(qt_low)

    if not specific_targets:
        return False

    for tgt in specific_targets:
        base = tgt.rsplit("/", 1)[-1].split(".")[0]
        parts = [p for p in re.split(r"[_./-]+", base) if len(p) >= 4]
        if tgt in answer_lower or (len(base) >= 4 and base in answer_lower):
            return False
        if any(p in answer_lower for p in parts):
            return False

    # Question targeted explicit code/file identifiers and answer missed them
    answer_cites_other = bool(
        re.search(r"(?:`[A-Za-z_][A-Za-z0-9_./-]*`|\b[a-z_]+\.(?:py|ts|tsx|js)\b)", answer_lower)
    )
    return answer_cites_other or bool(_HEDGING_UNCERTAINTY_RE.search(answer_lower))


def _is_keyword_stuffing(answer: str, answer_lower: str) -> bool:
    """Detect pure noun/keyword lists lacking prose glue words or relational verbs."""
    words = answer.split()
    if len(words) < 5:
        return False
    if _UNCERTAINTY_RE.search(answer_lower):
        return False
    if _PREDICATE_VERB_RE.search(answer_lower):
        return False
    lower_words = [re.sub(r"[^a-z]", "", w) for w in words]
    glue_count = sum(1 for w in lower_words if w in _FUNCTION_GLUE_WORDS)
    return glue_count == 0


def _normalize_word_root(word: str) -> str:
    w = word.lower()
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and len(w) > 4:
        return w[:-1]
    return w


def _answer_addresses_prompt_or_rubric(
    answer_lower: str,
    question_text: str,
    rubric: EvaluationRubric | dict[str, Any] | None,
) -> tuple[bool, int]:
    """Return (has_relevance_check_applicable, overlap_count) across tokens and semantic groups.

    Rejects single ambiguous verb/noun collisions (e.g. 'coordinate') when no domain
    entity, symbol, or second concept overlaps between the prompt and candidate answer.
    """
    anchor_parts = [question_text]
    if rubric is not None:
        if isinstance(rubric, EvaluationRubric):
            anchor_parts.extend(rubric.criteria)
            anchor_parts.extend(rubric.key_points)
        elif isinstance(rubric, dict):
            anchor_parts.extend(str(c) for c in rubric.get("criteria", []))
            anchor_parts.extend(str(k) for k in rubric.get("key_points", []))

    anchor_blob = " ".join(anchor_parts).lower()
    stopwords = {
        "what",
        "does",
        "this",
        "that",
        "with",
        "from",
        "into",
        "your",
        "about",
        "how",
        "why",
        "when",
        "where",
        "which",
        "would",
        "could",
        "explain",
        "describe",
        "detail",
        "walk",
        "project",
        "system",
        "code",
        "design",
        "handle",
        "handles",
        "handling",
        "works",
        "work",
        "used",
        "using",
        "make",
        "between",
        "within",
        "internal",
        "responsibility",
        "responsibilities",
        "implements",
        "implement",
        "behavior",
    }
    anchor_tokens = {t for t in re.findall(r"[a-z0-9_]{4,}", anchor_blob) if t not in stopwords}
    if len(anchor_tokens) < 2:
        return False, 0

    answer_tokens = set(re.findall(r"[a-z0-9_]{3,}", answer_lower))
    anchor_roots = {_normalize_word_root(t) for t in anchor_tokens}
    answer_roots = {_normalize_word_root(t) for t in answer_tokens}
    matched_roots = anchor_roots & answer_roots
    exact_hits = len(matched_roots)

    group_hits = 0
    for grp in _EQUIVALENT_TERM_GROUPS:
        if (anchor_tokens & grp) and (answer_tokens & grp):
            group_hits += 1

    total_hits = exact_hits + group_hits
    if (
        total_hits > 0
        and group_hits == 0
        and matched_roots.issubset(_AMBIGUOUS_SINGLE_OVERLAP_TERMS)
    ):
        return True, 0

    return True, total_hits


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-9 or norm_b <= 1e-9:
        return 0.0
    return round(dot / (norm_a * norm_b), 4)


def _compute_semantic_relevance(
    question_text: str,
    candidate_answer: str,
    embedding_provider: "BaseEmbeddingProvider | None",
) -> float | None:
    """Compute semantic similarity once when a real local semantic embedding model is injected."""
    if embedding_provider is None:
        return None
    model_id = (getattr(embedding_provider, "model_name", "") or "").lower()
    if "mock" in model_id:
        return None
    q_clean = (question_text or "").strip()
    a_clean = (candidate_answer or "").strip()
    if not q_clean or not a_clean:
        return None
    try:
        vecs = embedding_provider.embed_batch([q_clean, a_clean])
        if len(vecs) == 2:
            return _cosine_similarity(vecs[0], vecs[1])
    except Exception:
        return None
    return None


def normalize_context_chunks(
    chunks: Sequence[ContextChunkRef | dict[str, Any] | Any] | None,
) -> list[ContextChunkRef]:
    """Normalize input chunk collections into strongly-typed ContextChunkRef models."""
    if not chunks:
        return []

    normalized: list[ContextChunkRef] = []
    for c in chunks:
        if isinstance(c, ContextChunkRef):
            normalized.append(c)
        elif hasattr(c, "file_path") and hasattr(c, "content"):
            try:
                normalized.append(
                    ContextChunkRef(
                        file_path=str(getattr(c, "file_path", "unknown")),
                        start_line=getattr(c, "start_line", None),
                        end_line=getattr(c, "end_line", None),
                        symbol_name=getattr(c, "symbol_name", None),
                        content=str(getattr(c, "content", "")),
                        language=str(getattr(c, "language", "text")),
                        score=float(getattr(c, "score", 0.0)),
                    )
                )
            except Exception:
                continue
        elif isinstance(c, dict):
            try:
                normalized.append(
                    ContextChunkRef(
                        file_path=str(c.get("file_path", "unknown")),
                        start_line=c.get("start_line"),
                        end_line=c.get("end_line"),
                        symbol_name=c.get("symbol_name"),
                        content=str(c.get("content", "")),
                        language=str(c.get("language", "text")),
                        score=float(c.get("score", 0.0)),
                    )
                )
            except Exception:
                continue
    return normalized


def _split_contrastive_clauses(sentence: str) -> list[str]:
    """Split compound contrastive statements into atomic clauses while keeping short ones intact."""
    parts = re.split(
        r"(?:\s*;\s*|(?:,\s*|\s+)(?:while|whereas)\s+|,\s+(?:however|although|but)\s+|\s+[—–]\s+)",
        sentence.strip(),
        flags=re.IGNORECASE,
    )
    valid = [p.strip() for p in parts if p and len(p.strip()) >= 8]
    if len(valid) <= 1:
        base_clauses = [sentence.strip()]
    elif all(len(_meaningful_tokens(p)) >= 2 or "`" in p for p in valid):
        base_clauses = valid
    else:
        base_clauses = [sentence.strip()]

    result: list[str] = []
    for cl in base_clauses:
        result.extend(split_performance_metric_clauses(cl))
    return result


def _infer_environment(text_lower: str) -> str | None:
    is_local = bool(_ENV_LOCAL_RE.search(text_lower))
    is_prod = bool(_ENV_PROD_RE.search(text_lower))
    if is_local and not is_prod:
        return "local_dev"
    if is_prod and not is_local:
        return "production"
    return None


def _infer_role_scope(text_lower: str) -> str | None:
    has_cache = bool(_CACHE_ROLE_RE.search(text_lower))
    has_event = bool(_EVENT_ROLE_RE.search(text_lower))
    has_db = bool(_DB_ROLE_RE.search(text_lower))
    if has_cache and not has_db and not _EXCLUSIVITY_ASSERTION_RE.search(text_lower):
        return "cache"
    if has_event and not has_db and not _EXCLUSIVITY_ASSERTION_RE.search(text_lower):
        return "events"
    if has_db:
        return "database"
    if "auth" in text_lower or "jwt" in text_lower or "hmac" in text_lower:
        return "auth"
    return None


def _tech_aliases(tech: str) -> tuple[str, ...]:
    t = tech.lower()
    if t in ("postgres", "postgresql"):
        return ("postgres", "postgresql", "psycopg", "asyncpg", "with_for_update", "skip locked")
    if t in ("sqlite", "sqlite3"):
        return ("sqlite", "sqlite3", "sqlitesaver")
    if t in ("chroma", "chromadb"):
        return ("chroma", "chromadb")
    if t in ("mongo", "mongodb"):
        return ("mongodb", "mongo", "pymongo", "motor")
    return (t,)


def _is_tech_negated_or_conditional(
    clause_lower: str,
    tech: str,
    *,
    is_hypothetical_question: bool = False,
) -> bool:
    """Detect clause-scoped negation, past absence, self-correction, or hypothetical framing."""
    tech_esc = re.escape(tech.lower())
    # Split off contrastively excluded spans (e.g. 'Kafka without operating RabbitMQ or Redis')
    for excl_kw in ("without", "rather than", "instead of", "avoid", "avoiding", "unlike"):
        if excl_kw in clause_lower:
            _, tail = clause_lower.split(excl_kw, 1)
            if re.search(rf"\b{tech_esc}\b", tail):
                return True

    if _CLAUSE_HYPOTHETICAL_RE.search(clause_lower):
        return True

    if is_hypothetical_question and any(
        m in clause_lower for m in ("could", "would", "might", "if we", "suppose")
    ):
        return True

    # Pre-tech contraction or auxiliary negation in the same clause
    if re.search(
        rf"\b(?:don't|do not|doesn't|does not|didn't|did not|isn't|is not|"
        rf"aren't|are not|wasn't|was not|weren't|were not|haven't|hasn't|won't|"
        rf"can't|cannot|not|never|no|originally|previously)\b[^.?!]{{0,70}}\b{tech_esc}\b",
        clause_lower,
    ):
        return True

    # Post-subject passive or copula negation (e.g. 'MongoDB is not used', 'Redis isn't our db')
    if re.search(
        rf"\b{tech_esc}\b\s+(?:is|are|was|were|isn't|aren't|wasn't|weren't)\s+"
        rf"(?:not|never|no\b|absent|unused|unimplemented)?",
        clause_lower,
    ):
        if re.search(
            rf"\b{tech_esc}\b\s+(?:(?:is|are|was|were)\s+(?:not|never|no\b)|"
            rf"(?:isn't|aren't|wasn't|weren't))",
            clause_lower,
        ):
            return True

    return False


def _tech_present_in_evidence(tech: str, context_chunks: Sequence[ContextChunkRef]) -> bool:
    """Return True if tech itself appears affirmatively in any retrieved repository chunk."""
    aliases = _tech_aliases(tech)
    for chunk in context_chunks:
        text = f"{chunk.file_path}\n{chunk.content}".lower()
        for line in text.splitlines():
            stripped = line.strip()
            if any(
                f"{neg} {al}" in stripped
                for neg in ("rather than", "instead of", "without", "not using", "no ")
                for al in aliases
            ):
                continue
            if any(re.search(rf"\b{re.escape(al)}\b", stripped) for al in aliases):
                return True
    return False


def extract_deterministic_claims(candidate_answer: str) -> list[ExtractedClaim]:
    """Deconstruct a candidate answer into atomic clause-level propositions.

    Deterministic decomposition preserves independent claims across contrastive
    clauses (e.g. dev vs prod, uncertainty followed by concrete claim, or retraction
    followed by correction) with structured polarity, role scope, and environment.
    """
    cleaned = (candidate_answer or "").strip()
    if not cleaned:
        return []

    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    claims: list[ExtractedClaim] = []

    for sentence in raw_sentences:
        sent_clean = sentence.strip()
        if not sent_clean or is_conversational_filler(sent_clean):
            continue

        sub_clauses = _split_contrastive_clauses(sent_clean)
        has_retract_pair = (
            len(sub_clauses) >= 2
            and bool(_SELF_CORRECTION_RETRACT_RE.search(sub_clauses[0]))
            and bool(_SELF_CORRECTION_REPLACE_RE.search(sub_clauses[1]))
        )

        for c_idx, clause in enumerate(sub_clauses):
            s = clause.strip()
            if not s or is_conversational_filler(s):
                continue

            meaningful_cnt = len(_meaningful_tokens(s))
            tokens_low = re.findall(r"[a-zA-Z0-9_]+", s.lower())
            has_tech_marker = bool(
                re.search(r"(?:`[^`]+`|\.\w{1,4}\b|\(\)|HTTP\s*\d+|SQLite|WAL)", s, re.IGNORECASE)
            ) or any(t in _CONCISE_TECH_TERMS for t in tokens_low)
            if meaningful_cnt < 2 and not has_tech_marker:
                continue
            if len(s) < 6 and not has_tech_marker:
                continue

            lower = s.lower()
            is_retracted = has_retract_pair and c_idx == 0
            is_uncertain = bool(_CLAUSE_UNCERTAINTY_RE.search(s))
            is_hypo = bool(_CLAUSE_HYPOTHETICAL_RE.search(s))
            is_exclusivity = bool(_EXCLUSIVITY_ASSERTION_RE.search(s))
            env = _infer_environment(lower)
            role_scope = _infer_role_scope(lower)

            has_explicit_neg = bool(
                re.search(
                    r"\b(?:don't|doesn't|didn't|isn't|aren't|is not|are not|was not|"
                    r"do not|does not|did not|never|without)\b",
                    lower,
                )
            )

            if is_retracted or (has_retract_pair and c_idx == 1):
                polarity = "negated" if is_retracted else "affirmative"
            elif is_uncertain:
                polarity = "uncertain"
            elif is_hypo:
                polarity = "conditional"
            elif has_explicit_neg and not any(
                w in lower for w in ("because", "executes", "commits", "persists", "uses")
            ):
                polarity = "negated"
            else:
                polarity = "affirmative"

            if is_uncertain:
                cat = ClaimCategory.UNCERTAINTY
            elif is_retracted:
                cat = ClaimCategory.CORRECTION
            elif is_hypo:
                cat = ClaimCategory.HYPOTHETICAL
            elif polarity == "negated":
                cat = ClaimCategory.NEGATION
            elif _BENCHMARK_CLAIM_RE.search(lower) or has_unverified_performance_metric(lower):
                cat = ClaimCategory.BENCHMARK
            elif _MOTIVATION_CLAIM_RE.search(lower):
                cat = ClaimCategory.MOTIVATION
            elif any(
                w in lower for w in ("architecture", "pattern", "layer", "module", "decouple")
            ):
                cat = ClaimCategory.ARCHITECTURE
            elif any(w in lower for w in ("error", "exception", "try", "catch", "raise", "fail")):
                cat = ClaimCategory.ERROR_HANDLING
            elif any(
                w in lower
                for w in (
                    "sqlite",
                    "fastapi",
                    "chroma",
                    "redis",
                    "postgres",
                    "kafka",
                    "rabbitmq",
                    "mongodb",
                    "milvus",
                    "pinecone",
                    "supabase",
                    "ollama",
                    "library",
                    "package",
                    "dependency",
                )
            ):
                cat = ClaimCategory.DEPENDENCY
            elif any(w in lower for w in ("stream", "flow", "state", "pipeline", "checkpoint")):
                cat = ClaimCategory.DATA_FLOW
            elif any(term in lower for term in GENERAL_KNOWLEDGE_TERMS):
                cat = ClaimCategory.GENERAL_CONCEPT
            else:
                cat = ClaimCategory.IMPLEMENTATION

            claims.append(
                ExtractedClaim(
                    claim_id=f"c{len(claims) + 1}",
                    statement=s,
                    category=cat,
                    quote=s[:100],
                    polarity=polarity,
                    role_scope=role_scope,
                    environment=env,
                    is_exclusivity_claim=is_exclusivity,
                    is_retracted=is_retracted,
                )
            )

    return claims


# ---------------------------------------------------------------------------
# Evaluator Abstraction
# ---------------------------------------------------------------------------
class BaseEvaluator(ABC):
    """Abstract base class for answer evaluation and evidence-based fact-checking."""

    @abstractmethod
    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
    ) -> EnhancedEvaluationResult:
        """Evaluate a candidate's answer against repository evidence and rubric criteria.

        Args:
            question: The interview question text or GeneratedQuestion model.
            candidate_answer: The candidate's technical response.
            context_chunks: Ground-truth code chunks from the repository.
            rubric: Optional scoring rubric and key criteria.
            claims: Optional pre-extracted claims to evaluate.

        Returns:
            EnhancedEvaluationResult containing claim verifications, discrepancies,
            4-dimension rubric scores, and backward-compatible overall metrics.
        """


# ---------------------------------------------------------------------------
# FactCheckingEvaluator (Deterministic Engine)
# ---------------------------------------------------------------------------
class FactCheckingEvaluator(BaseEvaluator):
    """Deterministic fact-checking evaluator comparing claims against supplied repository chunks.

    DESIGN & LIMITATIONS:
    - Verifies candidate claims strictly using supplied context chunks without external LLMs.
    - Matches file paths, symbols, and architectural patterns present in the code evidence.
    - Never invents file paths, line numbers, or code snippets.
    - Claims without matching evidence are marked UNVERIFIED_INSUFFICIENT_EVIDENCE rather than
      false or contradicted, preventing false-negative penalties.
    - Contradictions are detected only when evidence explicitly refutes an asserted technology
      or mechanics, producing a DiscrepancyReport with exact citations.
    """

    def __init__(
        self,
        embedding_provider: "BaseEmbeddingProvider | None" = None,
        evaluation_mode: EvaluationMode = EvaluationMode.DETERMINISTIC,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.evaluation_mode = evaluation_mode

    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
        embedding_provider: "BaseEmbeddingProvider | None" = None,
    ) -> EnhancedEvaluationResult:
        """Deterministically evaluate the candidate answer against repository evidence."""
        cleaned_answer = (candidate_answer or "").strip()
        if not cleaned_answer:
            return self._build_empty_answer_result()

        normalized_chunks = normalize_context_chunks(context_chunks)
        question_text = _extract_q_text(question)
        is_hypothetical_question = bool(_HYPOTHETICAL_Q_RE.search(question_text))

        active_emb = (
            embedding_provider if embedding_provider is not None else self.embedding_provider
        )
        relevance_similarity = _compute_semantic_relevance(
            question_text, cleaned_answer, active_emb
        )

        # Use provided claims or extract deterministically
        active_claims = (
            claims if claims is not None else extract_deterministic_claims(cleaned_answer)
        )

        verifications: list[ClaimVerification] = []
        discrepancies: list[DiscrepancyReport] = []
        coexisting_role_deferred = False

        for claim in active_claims:
            verification, discrepancy, deferred_coexist = self._verify_single_claim_with_flags(
                claim,
                normalized_chunks,
                is_hypothetical_question=is_hypothetical_question,
            )
            if deferred_coexist:
                coexisting_role_deferred = True
            verifications.append(verification)
            if discrepancy is not None:
                discrepancies.append(discrepancy)

        # Compute dimension scores
        dimensions = self._score_dimensions(
            cleaned_answer,
            active_claims,
            verifications,
            rubric,
            question_text=question_text,
            is_hypothetical_question=is_hypothetical_question,
            relevance_similarity=relevance_similarity,
        )

        # Synthesize qualitative feedback and strengths/weaknesses
        strengths, weaknesses, feedback, suggestions = self._synthesize_feedback(
            cleaned_answer,
            verifications,
            discrepancies,
            dimensions,
            question_text=question_text,
            rubric=rubric,
            is_hypothetical_question=is_hypothetical_question,
        )

        # Follow-up is warranted if there are explicit discrepancies against repository code,
        # or if candidate statements were directly contradicted or accuracy is weak (< 3.0).
        should_follow_up = (
            len(discrepancies) > 0
            or any(v.verdict == ClaimVerdict.CONTRADICTED for v in verifications)
            or dimensions.technical_accuracy.score < 3.0
        )

        # Pure admissions of uncertainty never establish repo-code grounding.
        all_uncertain = _is_pure_uncertainty(cleaned_answer.lower()) or (
            bool(active_claims) and all(c.polarity == "uncertain" for c in active_claims)
        )

        # Repo-code grounding requires at least one verified implementation citation
        # (never doc-only, candidate-reported, or uncertainty-only) with zero discrepancies.
        has_impl_support = any(
            v.verdict == ClaimVerdict.SUPPORTED
            and v.evidence_basis != EvidenceBasis.DOCUMENTED
            and v.evidence_basis != EvidenceBasis.CANDIDATE_REPORTED
            for v in verifications
        )
        grounded_in_evidence = bool(
            not all_uncertain and normalized_chunks and has_impl_support and len(discrepancies) == 0
        )

        confidence_status, review_reasons = self._assess_evaluation_confidence(
            cleaned_answer=cleaned_answer,
            normalized_chunks=normalized_chunks,
            active_claims=active_claims,
            verifications=verifications,
            discrepancies=discrepancies,
            dimensions=dimensions,
            has_impl_support=has_impl_support,
            is_hypothetical_question=is_hypothetical_question,
            coexisting_role_deferred=coexisting_role_deferred,
            relevance_similarity=relevance_similarity,
        )

        # Confidence scalar: Reflects evidence availability (1.0 when evidence backs verdict).
        has_evidence_backed_verdict = any(
            v.verdict in (ClaimVerdict.SUPPORTED, ClaimVerdict.CONTRADICTED) for v in verifications
        )
        if not normalized_chunks:
            confidence_score = 0.5
        elif has_evidence_backed_verdict:
            confidence_score = 1.0
        else:
            confidence_score = 0.7

        return EnhancedEvaluationResult(
            feedback=feedback,
            correctness=(len(discrepancies) == 0 and dimensions.average_score() >= 3.0),
            strengths=strengths,
            weaknesses=weaknesses,
            suggested_improvements=suggestions,
            should_follow_up=should_follow_up,
            dimensions=dimensions,
            claims=active_claims,
            verifications=verifications,
            discrepancies=discrepancies,
            grounded_in_evidence=grounded_in_evidence,
            confidence_score=confidence_score,
            confidence_status=confidence_status,
            semantic_review_required=(
                confidence_status
                in (
                    EvaluationConfidence.SEMANTIC_REVIEW_REQUIRED,
                    EvaluationConfidence.INSUFFICIENT_EVIDENCE,
                )
            ),
            semantic_review_reasons=review_reasons,
            evaluation_mode=self.evaluation_mode,
            relevance_similarity=relevance_similarity,
        )

    def _verify_single_claim(
        self,
        claim: ExtractedClaim,
        context_chunks: list[ContextChunkRef],
        *,
        is_hypothetical_question: bool = False,
    ) -> tuple[ClaimVerification, DiscrepancyReport | None]:
        """Verify an individual claim against supplied context with epistemic precision."""
        verif, disc, _ = self._verify_single_claim_with_flags(
            claim,
            context_chunks,
            is_hypothetical_question=is_hypothetical_question,
        )
        return verif, disc

    def _verify_single_claim_with_flags(
        self,
        claim: ExtractedClaim,
        context_chunks: list[ContextChunkRef],
        *,
        is_hypothetical_question: bool = False,
    ) -> tuple[ClaimVerification, DiscrepancyReport | None, bool]:
        """Verify a claim and signal whether scope-coexistence deferred a contradiction check."""
        claim_lower = claim.statement.lower()
        coexisting_deferred = False

        if claim.is_retracted:
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.CANDIDATE_REPORTED,
                    reasoning=(
                        "Candidate retracted or clarified this prior statement; evaluated "
                        "alongside the updated explanation."
                    ),
                    citations=[],
                ),
                None,
                False,
            )

        if claim.polarity == "uncertain":
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.INSUFFICIENT_EVIDENCE,
                    reasoning=(
                        "Candidate expressed uncertainty on this point; no factual claim is "
                        "verified against repository code."
                    ),
                    citations=[],
                ),
                None,
                False,
            )

        if not context_chunks:
            if claim.category == ClaimCategory.GENERAL_CONCEPT or any(
                term in claim_lower for term in GENERAL_KNOWLEDGE_TERMS
            ):
                return (
                    ClaimVerification(
                        claim_id=claim.claim_id,
                        verdict=ClaimVerdict.GENERAL_KNOWLEDGE,
                        evidence_basis=EvidenceBasis.REASONABLE_INFERENCE,
                        reasoning=(
                            "Claim asserts general software engineering or computer science "
                            "knowledge not specific to this repository."
                        ),
                        citations=[],
                    ),
                    None,
                    False,
                )
            if _MOTIVATION_CLAIM_RE.search(claim_lower):
                return (
                    ClaimVerification(
                        claim_id=claim.claim_id,
                        verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                        evidence_basis=EvidenceBasis.CANDIDATE_REPORTED,
                        reasoning=(
                            "Candidate-reported design motivation or priority; reasonable "
                            "conceptually, though intent is not verifiable from code alone."
                        ),
                        citations=[],
                    ),
                    None,
                    False,
                )
            if has_unverified_performance_metric(claim_lower) and claim.polarity != "conditional":
                return (
                    ClaimVerification(
                        claim_id=claim.claim_id,
                        verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                        evidence_basis=EvidenceBasis.UNSUPPORTED,
                        reasoning=(
                            "Specific quantitative or performance claim lacks supporting "
                            "evidence in retrieved repository context."
                        ),
                        citations=[],
                    ),
                    None,
                    False,
                )
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.INSUFFICIENT_EVIDENCE,
                    reasoning="No repository evidence was provided to verify this claim.",
                    citations=[],
                ),
                None,
                False,
            )

        # Step 1: Scope-aware contradiction check against retrieved repository evidence.
        # Technologies that legitimately coexist (e.g. PostgreSQL persistence + Redis caching,
        # Kafka events + PostgreSQL orders, SQLite local dev + PostgreSQL prod) are never
        # marked contradicted merely because another chunk mentions a different technology.
        for asserted_tech, contradictions in KNOWN_CONTRADICTIONS.items():
            if not re.search(rf"\b{re.escape(asserted_tech)}\b", claim_lower):
                continue

            if claim.polarity == "conditional" or _is_tech_negated_or_conditional(
                claim_lower,
                asserted_tech,
                is_hypothetical_question=is_hypothetical_question,
            ):
                continue

            if claim.polarity == "negated":
                continue

            tech_in_repo = _tech_present_in_evidence(asserted_tech, context_chunks)
            if tech_in_repo and not claim.is_exclusivity_claim:
                continue

            if claim.environment == "local_dev" and not claim.is_exclusivity_claim:
                coexisting_deferred = True
                continue

            for actual_key, reason_desc in contradictions.items():
                if (
                    claim.role_scope in ("cache", "events")
                    and not claim.is_exclusivity_claim
                    and actual_key in ("postgres", "postgresql", "sqlite", "chroma")
                ):
                    coexisting_deferred = True
                    continue

                if actual_key == "postgres":
                    matched_chunks = [
                        c
                        for c in context_chunks
                        if any(
                            re.search(rf"\b{re.escape(al)}\b", f"{c.content} {c.file_path}".lower())
                            for al in _tech_aliases("postgres")
                        )
                    ]
                else:
                    matched_chunks = [
                        c
                        for c in context_chunks
                        if actual_key in f"{c.content} {c.file_path}".lower()
                    ]

                for chunk in matched_chunks:
                    exp = (
                        f"Candidate claimed {asserted_tech.upper()} but code "
                        f"in `{chunk.file_path}` {reason_desc}."
                    )
                    citation = EvidenceCitation(
                        file_path=chunk.file_path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        symbol_name=chunk.symbol_name,
                        snippet=chunk.content[:250] if chunk.content else None,
                        rationale=exp,
                        evidence_basis=EvidenceBasis.CONTRADICTED,
                    )
                    disc = DiscrepancyReport(
                        discrepancy_id=f"disc_{claim.claim_id}",
                        claim_id=claim.claim_id,
                        claimed_assertion=claim.statement,
                        actual_codebase_behavior=f"In `{chunk.file_path}`, {reason_desc}.",
                        severity=DiscrepancySeverity.CRITICAL,
                        evidence_citations=[citation],
                        explanation=exp,
                    )
                    verif = ClaimVerification(
                        claim_id=claim.claim_id,
                        verdict=ClaimVerdict.CONTRADICTED,
                        evidence_basis=EvidenceBasis.CONTRADICTED,
                        reasoning=exp,
                        citations=[citation],
                        contradiction_detail=exp,
                    )
                    return verif, disc, False

        # Step 1.5: Quantitative performance/SLA/throughput/latency assertions require literal
        # benchmark/doc evidence — executable implementation snippets alone cannot prove them.
        if (
            claim.polarity != "conditional"
            and has_unverified_performance_metric(claim_lower)
            and not is_metric_literally_in_chunks(claim.statement, context_chunks)
        ):
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.UNSUPPORTED,
                    reasoning=(
                        f"Quantitative performance or SLA claim ('{claim.statement}') cannot be "
                        "verified from implementation logic alone without benchmark or "
                        "measurement evidence."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        # Step 2: Evaluate corroborating chunks by epistemic strength & specificity
        claim_tokens = _meaningful_tokens(claim.statement)
        has_behavioral_assertion = bool(_BEHAVIORAL_VERB_RE.search(claim_lower))

        impl_matches: list[tuple[int, ContextChunkRef, str]] = []
        doc_matches: list[tuple[int, ContextChunkRef, str]] = []
        import_dep_matches: list[tuple[int, ContextChunkRef, str]] = []
        rejected_import_files: list[str] = []

        for chunk in context_chunks:
            fp_low = chunk.file_path.replace("\\", "/").lstrip("./").lower()
            content_low = (chunk.content or "").lower()
            blob = f"{fp_low} {(chunk.symbol_name or '').lower()} {content_low}"
            blob_tokens = set(re.findall(r"[a-z0-9_]{3,}", blob))

            sym_hit = bool(
                chunk.symbol_name
                and len(chunk.symbol_name) >= 4
                and chunk.symbol_name.lower() in claim_lower
            )
            file_basename = fp_low.rsplit("/", 1)[-1].split(".")[0]
            specific_basename_hit = bool(
                len(file_basename) >= 5
                and file_basename not in _GENERIC_FILENAMES
                and file_basename in claim_lower
            )
            exact_path_hit = fp_low in claim_lower
            token_hits = sum(
                1 for tok in claim_tokens if _token_stem_matches_blob(tok, blob, blob_tokens)
            )
            min_token_req = 2 if len(claim_tokens) <= 5 else 3

            doc_flag = is_doc_file(chunk.file_path)
            import_only = is_import_only_chunk(
                chunk.content, symbol_name=chunk.symbol_name, file_path=chunk.file_path
            )

            # Behavioral propositions cannot be proven by a standalone import statement
            if import_only:
                if exact_path_hit or token_hits >= 1 or sym_hit:
                    if has_behavioral_assertion:
                        if chunk.file_path not in rejected_import_files:
                            rejected_import_files.append(chunk.file_path)
                    else:
                        rat = (
                            f"Import statement in `{chunk.file_path}` confirms dependency "
                            "reference only (runtime behavior not shown in snippet)."
                        )
                        import_dep_matches.append((1 + token_hits, chunk, rat))
                continue

            if doc_flag:
                if exact_path_hit or token_hits >= max(
                    2, min_token_req - (1 if len(claim_tokens) <= 6 else 0)
                ):
                    rat = (
                        f"Documented in `{chunk.file_path}` "
                        f"(lines {chunk.start_line or '?'}-{chunk.end_line or '?'}); "
                        "reflects project documentation rather than runtime code."
                    )
                    doc_matches.append((token_hits + (2 if exact_path_hit else 0), chunk, rat))
                continue

            # Executable implementation chunk (function, class, or non-import module logic)
            code_only_low = _strip_comments_and_docstrings(chunk.content or "").lower()
            code_only_blob = f"{fp_low} {(chunk.symbol_name or '').lower()} {code_only_low}"
            code_only_tokens = set(re.findall(r"[a-z0-9_]{3,}", code_only_blob))
            specific_claim_tokens = [
                t for t in claim_tokens if t.lower() not in _GENERIC_IMPL_TOKENS
            ]
            specific_code_hits = sum(
                1
                for tok in specific_claim_tokens
                if _token_stem_matches_blob(tok, code_only_blob, code_only_tokens)
            )
            min_spec = max(2, min_token_req - (0 if len(specific_claim_tokens) <= 4 else 0))
            has_domain_impl_overlap = (
                exact_path_hit
                or specific_basename_hit
                or (sym_hit and (specific_code_hits >= 1 or len(claim_tokens) <= 3))
                or specific_code_hits >= min_spec
            )
            strong_code_match = bool(
                has_domain_impl_overlap
                and (
                    (sym_hit and (token_hits >= 1 or len(claim_tokens) <= 3))
                    or (exact_path_hit and token_hits >= 1)
                    or (specific_basename_hit and specific_code_hits >= 2)
                    or (specific_code_hits >= min_token_req)
                )
            )
            if strong_code_match:
                sym_part = f" (symbol `{chunk.symbol_name}`)" if chunk.symbol_name else ""
                line_part = (
                    f" (lines {chunk.start_line}-{chunk.end_line})"
                    if chunk.start_line and chunk.end_line
                    else ""
                )
                rat = (
                    f"Verified against implementation code in `{chunk.file_path}`"
                    f"{sym_part}{line_part}."
                )
                score_rank = token_hits + (4 if sym_hit else 0) + (3 if exact_path_hit else 0)
                impl_matches.append((score_rank, chunk, rat))

        if impl_matches:
            impl_matches.sort(key=lambda x: x[0], reverse=True)
            chosen = impl_matches[:2]
            citations = [
                EvidenceCitation(
                    file_path=c.file_path,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    symbol_name=c.symbol_name,
                    snippet=c.content[:250] if c.content else None,
                    rationale=rat,
                    evidence_basis=EvidenceBasis.VERIFIED_IMPLEMENTATION,
                )
                for _, c, rat in chosen
            ]
            cited_labels = ", ".join(dict.fromkeys(f"`{c.file_path}`" for c in citations))
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_basis=EvidenceBasis.VERIFIED_IMPLEMENTATION,
                    reasoning=f"Corroborated by implementation code in {cited_labels}.",
                    citations=citations,
                ),
                None,
                coexisting_deferred,
            )

        if doc_matches:
            doc_matches.sort(key=lambda x: x[0], reverse=True)
            chosen = doc_matches[:2]
            citations = [
                EvidenceCitation(
                    file_path=c.file_path,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    symbol_name=c.symbol_name,
                    snippet=c.content[:250] if c.content else None,
                    rationale=rat,
                    evidence_basis=EvidenceBasis.DOCUMENTED,
                )
                for _, c, rat in chosen
            ]
            cited_labels = ", ".join(dict.fromkeys(f"`{c.file_path}`" for c in citations))
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_basis=EvidenceBasis.DOCUMENTED,
                    reasoning=f"Documented in {cited_labels} (reflects documentation intent).",
                    citations=citations,
                ),
                None,
                coexisting_deferred,
            )

        if import_dep_matches:
            import_dep_matches.sort(key=lambda x: x[0], reverse=True)
            chosen = import_dep_matches[:2]
            citations = [
                EvidenceCitation(
                    file_path=c.file_path,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    symbol_name=c.symbol_name,
                    snippet=c.content[:250] if c.content else None,
                    rationale=rat,
                    evidence_basis=EvidenceBasis.REASONABLE_INFERENCE,
                )
                for _, c, rat in chosen
            ]
            cited_labels = ", ".join(dict.fromkeys(f"`{c.file_path}`" for c in citations))
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_basis=EvidenceBasis.REASONABLE_INFERENCE,
                    reasoning=f"Dependency import referenced in {cited_labels}.",
                    citations=citations,
                ),
                None,
                coexisting_deferred,
            )

        if claim.polarity == "conditional":
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.REASONABLE_INFERENCE,
                    reasoning=(
                        "Conditional or hypothetical future proposal; evaluated on architectural "
                        "reasoning without assuming current implementation."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        # Step 3: Check unsupported quantitative/infra claims before general knowledge
        if _BENCHMARK_CLAIM_RE.search(claim_lower) or _UNVERIFIED_INFRA_CLAIM_RE.search(
            claim_lower
        ):
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.UNSUPPORTED,
                    reasoning=(
                        f"Quantitative or infra claim ('{claim.statement}') lacks "
                        "supporting evidence in retrieved repository snippets."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        # Step 4: Check if uncorroborated claim is general knowledge (word-boundary safe)
        if claim.category == ClaimCategory.GENERAL_CONCEPT or _has_general_knowledge_term(
            claim_lower
        ):
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.GENERAL_KNOWLEDGE,
                    evidence_basis=EvidenceBasis.REASONABLE_INFERENCE,
                    reasoning=(
                        "Claim asserts general software engineering or computer science "
                        "knowledge not specific to this repository."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        # Step 5: Distinguish candidate-reported motivations & engineering trade-offs
        if _MOTIVATION_CLAIM_RE.search(claim_lower):
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.CANDIDATE_REPORTED,
                    reasoning=(
                        "Candidate-reported design rationale or priority; reasonable conceptually, "
                        "though authorial intent cannot be independently verified from code alone."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        if _TRADEOFF_REASONING_RE.search(claim_lower):
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.REASONABLE_INFERENCE,
                    reasoning=(
                        "Reasonable architectural/engineering trade-off analysis consistent "
                        "with system context, though runtime metrics are not proven in code."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        if rejected_import_files:
            files_str = ", ".join(f"`{p}`" for p in rejected_import_files[:2])
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    evidence_basis=EvidenceBasis.INSUFFICIENT_EVIDENCE,
                    reasoning=(
                        f"Retrieved snippets in {files_str} show import headers only and do "
                        "not independently verify the claimed runtime behavior."
                    ),
                    citations=[],
                ),
                None,
                coexisting_deferred,
            )

        # Step 5: Insufficient evidence fallback (never assume false)
        return (
            ClaimVerification(
                claim_id=claim.claim_id,
                verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                evidence_basis=EvidenceBasis.INSUFFICIENT_EVIDENCE,
                reasoning=(
                    "Supplied repository context chunks do not contain code discussing "
                    f"'{claim.statement}'. Evidence is insufficient to corroborate or refute."
                ),
                citations=[],
            ),
            None,
            coexisting_deferred,
        )

    def _score_dimensions(
        self,
        answer: str,
        claims: list[ExtractedClaim],
        verifications: list[ClaimVerification],
        rubric: EvaluationRubric | dict[str, Any] | None,
        *,
        question_text: str = "",
        is_hypothetical_question: bool = False,
        relevance_similarity: float | None = None,
    ) -> EvaluationDimensions:
        """Compute question-aware, normalized 1.0-5.0 rubric scores."""
        answer_lower = answer.lower()

        supported = [v for v in verifications if v.verdict == ClaimVerdict.SUPPORTED]
        contradicted = [v for v in verifications if v.verdict == ClaimVerdict.CONTRADICTED]
        general = [v for v in verifications if v.verdict == ClaimVerdict.GENERAL_KNOWLEDGE]

        impl_supported = [
            v
            for v in supported
            if v.evidence_basis in (EvidenceBasis.VERIFIED_IMPLEMENTATION, None)
        ]
        doc_supported = [v for v in supported if v.evidence_basis == EvidenceBasis.DOCUMENTED]
        dep_inferred = [
            v for v in supported if v.evidence_basis == EvidenceBasis.REASONABLE_INFERENCE
        ]
        cand_reported = [
            v for v in verifications if v.evidence_basis == EvidenceBasis.CANDIDATE_REPORTED
        ]
        unsupported_claims = [
            v for v in verifications if v.evidence_basis == EvidenceBasis.UNSUPPORTED
        ]

        applicable_dims, weights = infer_question_dimension_policy(question_text, rubric)
        app_set = set(applicable_dims)

        check_relevance, prompt_overlap = _answer_addresses_prompt_or_rubric(
            answer_lower, question_text, rubric
        )
        is_uncertainty = _is_pure_uncertainty(answer_lower) or (
            bool(claims) and all(c.polarity == "uncertain" for c in claims)
        )
        has_partial_uncertainty = (
            not is_uncertainty and bool(claims) and any(c.polarity == "uncertain" for c in claims)
        )
        semantic_rescue = relevance_similarity is not None and relevance_similarity >= 0.25
        semantic_off_topic = relevance_similarity is not None and relevance_similarity < 0.18
        is_purpose_question = bool(
            re.search(
                r"\b(?:problem|purpose|challenges?|led you to build|why did you build|"
                r"primary users|intended users|target users|who relies|motivation|"
                r"why was|main value)\b",
                question_text.lower(),
            )
        )
        is_decision_question = bool(
            re.search(
                r"\b(?:why did|why choose|led to the choice|design consideration\w*|"
                r"trade[- ]?off\w*|choose|alternative\w*|ordering|rather than|"
                r"constraint\w*)\b",
                question_text.lower(),
            )
        )
        is_arch_question = bool(
            re.search(
                r"\b(?:architect\w*|interact\w*|component\w*|boundar\w*|workflow|"
                r"data flow|divide responsibilities|separated|separation|persisten\w*)\b",
                question_text.lower(),
            )
        )
        q_long_words = re.findall(r"[a-z0-9_]{4,}", question_text.lower())
        is_irrelevant = bool(
            check_relevance
            and (rubric is not None or len(q_long_words) >= 3)
            and not supported
            and not contradicted
            and not general
            and not is_uncertainty
            and ((prompt_overlap == 0 and not semantic_rescue) or semantic_off_topic)
        )

        # Semantic structure signals (not requiring verbose buzzwords)
        has_causal_reasoning = any(
            m in answer_lower
            for m in (
                "because",
                "so that",
                "to avoid",
                "to prevent",
                "to optimize",
                "trade-off",
                "tradeoff",
                "rather than",
                "instead of",
                "allows",
                "ensures",
                "wanted",
                "over ",
            )
        )
        has_equivalent_arch_structure = any(
            w in answer_lower
            for w in (
                "decouple",
                "isolate",
                "boundary",
                "boundaries",
                "interface",
                "layer",
                "modularity",
                "trade-off",
                "tradeoff",
                "separat",
                "responsib",
                "independent",
                "pipeline",
                "workflow",
                "orchestrat",
                "divide",
            )
        )
        has_mechanics = any(
            w in answer_lower
            for w in (
                "function",
                "method",
                "class",
                "variable",
                "loop",
                "state",
                "parameter",
                "return",
                "raises",
                "validat",
                "filter",
                "check",
                "query",
                "execute",
                "stores",
                "retriev",
            )
        )
        has_symbol_citation = bool(
            re.search(r"(?:`[A-Za-z_][A-Za-z0-9_./\[\]-]*`|\w+\(\)|\.py\b|\.ts\b|\.tsx\b)", answer)
        )
        has_edge = any(
            w in answer_lower
            for w in (
                "timeout",
                "exception",
                "retry",
                "failure",
                "fail",
                "degrad",
                "unavailable",
                "unreachable",
                "error",
                "invalid",
                "fallback",
                "boundary",
                "guard",
                "race condition",
                "deadlock",
                "override",
                "missing model",
                "not running",
                "offline",
            )
        )

        has_hedging = bool(_HEDGING_UNCERTAINTY_RE.search(answer_lower))
        has_omission_recall = bool(_INCOMPLETE_RECALL_RE.search(answer_lower))
        is_kw_stuffing = _is_keyword_stuffing(answer, answer_lower)
        off_target_module = _question_targets_miss_answer(question_text, answer_lower)

        # 1. Technical Accuracy (always applicable, 1.0 - 5.0)
        acc_strengths: list[str] = []
        if is_uncertainty:
            acc_score = 1.5
            acc_rationale = (
                "Candidate expressed uncertainty and did not provide a technical explanation."
            )
            acc_gaps = [
                "Candidate indicated uncertainty; revisit core behavior with concrete context."
            ]
        elif is_irrelevant:
            acc_score = 1.2
            acc_rationale = "Answer does not address the question objective or expected rubric."
            acc_strengths = []
            acc_gaps = ["Response does not answer what was asked."]
        elif is_kw_stuffing:
            acc_score = 2.0
            acc_rationale = (
                "Response lists technical keywords without explaining mechanisms or relationships."
            )
            acc_strengths = []
            acc_gaps = [
                "Explain how these components interact or execute rather than listing names."
            ]
        elif contradicted:
            base_acc = 2.0 if impl_supported else 1.4
            acc_score = max(1.0, round(base_acc - 0.4 * max(0, len(contradicted) - 1), 1))
            acc_rationale = (
                f"Candidate asserted {len(contradicted)} claim(s) directly "
                "contradicted by repository code."
            )
            acc_strengths = (
                ["Identified some supported details alongside the discrepancy."]
                if impl_supported
                else []
            )
            acc_gaps = [c.reasoning for c in contradicted]
        elif off_target_module and has_hedging:
            acc_score = 2.5
            acc_rationale = (
                "Response guessed about a different module instead of the asked target component."
            )
            acc_strengths = []
            acc_gaps = ["Focus directly on the specific file or symbol asked in the question."]
        elif impl_supported and not (
            is_purpose_question
            and not is_arch_question
            and not is_decision_question
            and not has_symbol_citation
        ):
            if has_hedging or has_omission_recall or unsupported_claims:
                acc_score = 3.5 if not off_target_module else 2.8
                acc_rationale = (
                    "Core claim aligns with code, though uncertainty or omitted details limit "
                    "demonstrated depth."
                )
                acc_strengths = ["Identified relevant repository behavior."]
                acc_gaps = [
                    "Clarify the exact function responsibilities and omitted details directly."
                ]
            else:
                acc_score = 4.8 if (len(impl_supported) >= 2 or has_symbol_citation) else 4.4
                acc_rationale = (
                    "Candidate statements accurately align with verified repository code."
                )
                acc_strengths = ["Factual claims verified against implementation code."]
                acc_gaps = []
        elif doc_supported or (
            impl_supported
            and is_purpose_question
            and not is_arch_question
            and not is_decision_question
        ):
            if is_purpose_question or is_arch_question or is_decision_question:
                if has_omission_recall or has_hedging:
                    acc_score = 3.4
                    acc_rationale = (
                        "Partially aligns with documentation, though incomplete recall or hedging "
                        "leaves key details missing."
                    )
                    acc_strengths = ["Captured part of the documented purpose."]
                    acc_gaps = [
                        "Clarify the remaining features or component responsibilities directly."
                    ]
                elif len(doc_supported) >= 2 or prompt_overlap >= 2:
                    acc_score = 4.4
                    acc_rationale = (
                        "Accurately aligns with repository documentation "
                        "for this conceptual/design question."
                    )
                    acc_strengths = ["Statements align with documented project purpose and design."]
                    acc_gaps = []
                else:
                    acc_score = 4.0
                    acc_rationale = (
                        "Accurately aligns with repository documentation "
                        "for this conceptual/design question."
                    )
                    acc_strengths = ["Statements align with documented project purpose and design."]
                    acc_gaps = []
            else:
                acc_score = 3.8
                acc_rationale = (
                    "Statements match repository documentation, though code execution "
                    "was not directly verified."
                )
                acc_strengths = ["Matches documented repository behavior."]
                acc_gaps = [
                    "Ground implementation claims in concrete functions or handlers where possible."
                ]
        elif dep_inferred:
            acc_score = 3.8
            acc_rationale = (
                "Dependency references match repository imports; "
                "deeper runtime behavior unverified in snippet."
            )
            acc_strengths = ["Accurately identified repository dependencies."]
            acc_gaps = []
        elif general:
            acc_score = 4.0
            acc_rationale = "General technical knowledge is accurate."
            acc_strengths = ["Accurate understanding of general engineering principles."]
            acc_gaps = [
                "Connect general principles directly to repository components where relevant."
            ]
        elif is_hypothetical_question and (prompt_overlap > 0 or semantic_rescue):
            acc_score = 4.2
            acc_rationale = (
                "Sound hypothetical engineering reasoning aligned with scenario constraints."
            )
            acc_strengths = ["Reasoned coherently about the hypothetical scenario."]
            acc_gaps = []
        elif (
            (is_purpose_question or is_decision_question)
            and (prompt_overlap > 0 or semantic_rescue)
            and (cand_reported or has_causal_reasoning)
        ):
            acc_score = 4.0
            acc_rationale = (
                "Sound conceptual explanation and candidate-reported rationale; internal "
                "intent cannot be independently proven from code alone."
            )
            acc_strengths = ["Articulated clear project motivation or decision rationale."]
            acc_gaps = []
        elif unsupported_claims and not has_causal_reasoning:
            acc_score = 3.5
            acc_rationale = (
                "Quantitative or specific claims lacked supporting evidence in retrieved snippets."
            )
            acc_strengths = []
            acc_gaps = ["Provide verifiable evidence or measurements for quantitative claims."]
        elif prompt_overlap > 0 or semantic_rescue:
            acc_score = 3.6
            acc_rationale = (
                "Conceptually relevant response, though repository snippets were "
                "insufficient to verify details."
            )
            acc_strengths = ["Addressed relevant concepts for the question."]
            acc_gaps = ["Retrieved snippets did not verify all specific assertions."]
        else:
            acc_score = 3.2
            acc_rationale = "Claims could not be verified against available repository snippets."
            acc_strengths = []
            acc_gaps = ["Insufficient evidence in retrieved snippets to corroborate claims."]

        # 2. Implementation Depth (only if applicable to the question)
        if "implementation_depth" not in app_set:
            depth_dim = DimensionScore(
                score=3.0,
                rationale=(
                    "Not assessed; code-level implementation depth was outside "
                    "this question's scope."
                ),
                strengths=[],
                gaps=[],
                applicable=False,
                weight=0.0,
            )
        else:
            if is_uncertainty or is_irrelevant or is_kw_stuffing:
                depth_score = 1.4 if (is_irrelevant or is_kw_stuffing) else 1.5
                depth_rationale = (
                    "No relevant implementation details provided."
                    if is_uncertainty
                    else "Response did not explain concrete execution mechanics or logic."
                )
                depth_strengths: list[str] = []
                depth_gaps = ["Explain how the requested module or function executes in code."]
            elif contradicted and not impl_supported:
                depth_score = 1.8
                depth_rationale = (
                    "Code-level explanation conflicts with actual repository implementation."
                )
                depth_strengths = []
                depth_gaps = [
                    "Align implementation details with actual repository modules and storage."
                ]
            elif off_target_module:
                depth_score = 2.4
                depth_rationale = (
                    "Referenced unrelated symbols rather than the target module requested."
                )
                depth_strengths = []
                depth_gaps = ["Trace the actual target function or module asked in the question."]
            elif impl_supported and (has_mechanics or has_symbol_citation):
                if has_hedging or has_omission_recall:
                    depth_score = 3.3
                    depth_rationale = (
                        "Identified high-level behavior but hedged on exact code-level details."
                    )
                    depth_strengths = ["Identified relevant repository behavior."]
                    depth_gaps = [
                        "Walk through concrete function names and edge checks without guessing."
                    ]
                else:
                    depth_score = (
                        4.7
                        if (len(impl_supported) >= 2 or (has_mechanics and has_symbol_citation))
                        else 4.4
                    )
                    depth_rationale = (
                        "Concise, concrete implementation explanation verified against code."
                    )
                    depth_strengths = [
                        "Grounded explanation citing concrete symbols or execution mechanics."
                    ]
                    depth_gaps = []
            elif doc_supported and has_symbol_citation:
                depth_score = 3.8
                depth_rationale = "Referenced concrete modules alongside documented flow."
                depth_strengths = ["Cited relevant repository files/symbols."]
                depth_gaps = ["Elaborate directly on function-level control or data handling."]
            elif impl_supported or (has_mechanics and prompt_overlap > 0):
                depth_score = 3.6
                depth_rationale = "Adequate implementation explanation covering key mechanics."
                depth_strengths = ["Described relevant component operations."]
                depth_gaps = [
                    "Trace concrete function behavior or state changes more specifically."
                ]
            else:
                depth_score = 2.4
                depth_rationale = "High-level response without concrete code mechanics requested."
                depth_strengths = []
                depth_gaps = [
                    "Reference the concrete functions, handlers, or data transformations involved."
                ]

            depth_dim = DimensionScore(
                score=depth_score,
                rationale=depth_rationale,
                strengths=depth_strengths,
                gaps=depth_gaps,
                applicable=True,
                weight=weights.get("implementation_depth", 1.0),
            )

        # 3. Architectural Clarity (only if applicable)
        if "architectural_clarity" not in app_set:
            arch_dim = DimensionScore(
                score=3.0,
                rationale=(
                    "Not assessed; architectural framing was outside this question's scope."
                ),
                strengths=[],
                gaps=[],
                applicable=False,
                weight=0.0,
            )
        else:
            if is_uncertainty or is_irrelevant or is_kw_stuffing:
                arch_score = 1.4 if (is_irrelevant or is_kw_stuffing) else 1.5
                arch_rationale = (
                    "Did not articulate architectural structure for the question."
                    if is_uncertainty
                    else "Architectural concepts or mechanisms were not coherently explained."
                )
                arch_strengths: list[str] = []
                arch_gaps = [
                    "Address the component relationships or design rationale asked in the prompt."
                ]
            elif contradicted and not impl_supported:
                arch_score = 1.8
                arch_rationale = (
                    "Stated system boundaries or dependencies conflict with codebase reality."
                )
                arch_strengths = []
                arch_gaps = [
                    "Reconcile stated system components with actual repository dependencies."
                ]
            elif is_purpose_question and not is_arch_question and not is_decision_question:
                has_value_or_user = any(
                    w in answer_lower
                    for w in (
                        "user",
                        "recruiter",
                        "developer",
                        "writer",
                        "team",
                        "solve",
                        "aims",
                        "helps",
                        "because",
                        "challenge",
                        "problem",
                    )
                )
                if (
                    (doc_supported or impl_supported or prompt_overlap >= 2)
                    and has_value_or_user
                    and not has_omission_recall
                    and not has_hedging
                    and len(answer.split()) >= 14
                ):
                    arch_score = 4.5 if len(answer.split()) >= 40 else 4.2
                    arch_rationale = (
                        "Clear articulation of problem scope, target users, and solution value."
                    )
                    arch_strengths = [
                        "Clearly connected the core problem to user value and key capabilities."
                    ]
                    arch_gaps = []
                elif prompt_overlap > 0:
                    arch_score = 3.5
                    arch_rationale = (
                        "Outlines project purpose, though core capabilities or "
                        "user workflow could be more complete."
                    )
                    arch_strengths = ["Identified the project's general purpose."]
                    arch_gaps = [
                        "Clarify all primary capabilities and how they solve users' problems."
                    ]
                else:
                    arch_score = 2.5
                    arch_rationale = (
                        "Brief purpose explanation lacking clear problem or user framing."
                    )
                    arch_strengths = []
                    arch_gaps = ["Explain the specific problem solved and who benefits from it."]
            elif is_decision_question or is_hypothetical_question:
                mentions_tradeoff = any(
                    w in answer_lower
                    for w in (
                        "trade-off",
                        "tradeoff",
                        "downside",
                        "limitation",
                        "cost",
                        "latency",
                        "complexity",
                        "risk",
                        "depend",
                        "rather than",
                        "instead of",
                        "over ",
                    )
                )
                if (has_causal_reasoning or has_equivalent_arch_structure) and mentions_tradeoff:
                    arch_score = (
                        4.6 if (impl_supported or doc_supported or prompt_overlap >= 2) else 4.2
                    )
                    arch_rationale = (
                        "Clear engineering rationale weighing alternatives, "
                        "constraints, and trade-offs."
                    )
                    arch_strengths = [
                        "Articulated decision rationale alongside concrete trade-offs."
                    ]
                    arch_gaps = []
                elif has_causal_reasoning or has_equivalent_arch_structure:
                    arch_score = 3.7
                    arch_rationale = (
                        "Explained design motivation, with room to examine "
                        "downsides or alternatives."
                    )
                    arch_strengths = ["Explained primary motivation for the chosen design."]
                    arch_gaps = [
                        "Examine downsides, constraints, or rejected alternatives explicitly."
                    ]
                else:
                    arch_score = 2.6
                    arch_rationale = (
                        "Stated design facts without explaining the underlying "
                        "engineering trade-offs."
                    )
                    arch_strengths = []
                    arch_gaps = [
                        "Explain why this approach was chosen and its practical trade-offs."
                    ]
            elif has_equivalent_arch_structure and (
                impl_supported or doc_supported or prompt_overlap > 0
            ):
                arch_score = 4.6 if (impl_supported or len(supported) >= 2) else 4.2
                arch_rationale = (
                    "Coherent breakdown of component responsibilities and system boundaries."
                )
                arch_strengths = [
                    "Articulated component separation and interaction boundaries clearly."
                ]
                arch_gaps = []
            elif (impl_supported or doc_supported or prompt_overlap > 0) and has_causal_reasoning:
                arch_score = 3.8
                arch_rationale = (
                    "Explained component relationships clearly using consistent terminology."
                )
                arch_strengths = ["Clear explanation of component responsibilities."]
                arch_gaps = []
            else:
                arch_score = 3.0
                arch_rationale = (
                    "General component overview; boundaries and interactions could be sharper."
                )
                arch_strengths = []
                arch_gaps = [
                    "Clarify how responsibilities and data flow across component boundaries."
                ]

            arch_dim = DimensionScore(
                score=arch_score,
                rationale=arch_rationale,
                strengths=arch_strengths,
                gaps=arch_gaps,
                applicable=True,
                weight=weights.get("architectural_clarity", 1.0),
            )

        # 4. Edge Case Awareness (ONLY when asked in question/angle)
        if "edge_case_awareness" not in app_set:
            edge_dim = DimensionScore(
                score=3.0,
                rationale=(
                    "Not assessed; failure modes or edge cases were outside this question's scope."
                ),
                strengths=[],
                gaps=[],
                applicable=False,
                weight=0.0,
            )
        else:
            if is_uncertainty or is_irrelevant:
                edge_score = 1.2 if is_irrelevant else 1.5
                edge_rationale = "Relevant failure modes or edge cases were not addressed."
                edge_strengths: list[str] = []
                edge_gaps = ["Address relevant failure handling or input validation behavior."]
            elif contradicted and not impl_supported:
                edge_score = 1.8
                edge_rationale = (
                    "Failure-mode discussion rests on inaccurate assumptions about the codebase."
                )
                edge_strengths = []
                edge_gaps = [
                    "Align failure handling with actual repository components and storage."
                ]
            elif has_edge and (impl_supported or prompt_overlap > 0):
                concrete_edge = any(
                    w in answer_lower
                    for w in (
                        "degrad",
                        "unavailable",
                        "unreachable",
                        "raise",
                        "timeout",
                        "invalid",
                        "fallback",
                        "status",
                        "health",
                        "busy",
                        "lock",
                    )
                )
                edge_score = 4.5 if concrete_edge else 4.0
                edge_rationale = (
                    "Addresses requested failure conditions, validation guards, or recovery."
                )
                edge_strengths = ["Addressed failure modes and defensive handling directly."]
                edge_gaps = []
            else:
                edge_score = 2.2
                edge_rationale = (
                    "Question asked about failure or validation handling, which was omitted."
                )
                edge_strengths = []
                edge_gaps = [
                    "Explain how invalid inputs, errors, or service degradation are handled."
                ]

            edge_dim = DimensionScore(
                score=edge_score,
                rationale=edge_rationale,
                strengths=edge_strengths,
                gaps=edge_gaps,
                applicable=True,
                weight=weights.get("edge_case_awareness", 1.0),
            )

        if has_partial_uncertainty and not acc_gaps:
            acc_gaps = ["Clarify the explicitly uncertain detail alongside the verified claim."]

        return EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=acc_score,
                rationale=acc_rationale,
                strengths=acc_strengths,
                gaps=acc_gaps,
                applicable=True,
                weight=weights.get("technical_accuracy", 1.0),
            ),
            implementation_depth=depth_dim,
            architectural_clarity=arch_dim,
            edge_case_awareness=edge_dim,
        )

    def _synthesize_feedback(
        self,
        answer: str,
        verifications: list[ClaimVerification],
        discrepancies: list[DiscrepancyReport],
        dimensions: EvaluationDimensions,
        *,
        question_text: str = "",
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        is_hypothetical_question: bool = False,
    ) -> tuple[list[str], list[str], str, list[str]]:
        """Compile question-grounded narrative feedback, strengths, weaknesses, and suggestions."""
        strengths: list[str] = []
        weaknesses: list[str] = []
        suggestions: list[str] = []

        applicable_dims = [
            d
            for d in (
                dimensions.technical_accuracy,
                dimensions.implementation_depth,
                dimensions.architectural_clarity,
                dimensions.edge_case_awareness,
            )
            if d.applicable
        ]
        for d in applicable_dims:
            strengths.extend(d.strengths)
            weaknesses.extend(d.gaps)

        if discrepancies:
            for disc in discrepancies:
                weaknesses.append(f"Contradiction: {disc.explanation}")
                suggestions.append(f"Review `{disc.claimed_assertion}` vs actual code behavior.")

        if dimensions.edge_case_awareness.applicable and dimensions.edge_case_awareness.score < 3.5:
            suggestions.append(
                "Explain how errors, invalid inputs, or degraded dependencies behave."
            )

        if (
            dimensions.implementation_depth.applicable
            and dimensions.implementation_depth.score < 3.5
        ):
            suggestions.append(
                "Reference the specific functions, handlers, or data checks involved."
            )

        if (
            dimensions.architectural_clarity.applicable
            and dimensions.architectural_clarity.score < 3.8
        ):
            if isinstance(rubric, EvaluationRubric) and rubric.criteria:
                suggestions.append(f"Address rubric goal: {rubric.criteria[0]}.")
            else:
                suggestions.append(
                    "Clarify component responsibilities or trade-offs more explicitly."
                )

        has_impl = any(
            v.evidence_basis == EvidenceBasis.VERIFIED_IMPLEMENTATION for v in verifications
        )
        has_doc = any(v.evidence_basis == EvidenceBasis.DOCUMENTED for v in verifications)
        has_reported = any(
            v.evidence_basis == EvidenceBasis.CANDIDATE_REPORTED for v in verifications
        )
        has_unsupp = any(v.evidence_basis == EvidenceBasis.UNSUPPORTED for v in verifications)

        parts: list[str] = []
        if discrepancies:
            parts.append(
                f"The answer contained {len(discrepancies)} factual discrepancy against "
                f"repository evidence: {discrepancies[0].explanation}"
            )
        elif _is_pure_uncertainty(answer.lower()):
            parts.append(
                "You indicated uncertainty rather than explaining "
                "the requested component or rationale."
            )
        elif dimensions.technical_accuracy.score <= 1.5:
            parts.append(
                "The response does not address the technical question asked "
                "or lacks relevant grounding."
            )
        else:
            if has_impl and has_doc:
                parts.append(
                    "Accurate response corroborated by both repository "
                    "implementation code and documentation."
                )
            elif has_impl:
                parts.append(
                    "Accurate technical explanation directly verified "
                    "against repository implementation code."
                )
            elif has_doc:
                parts.append(
                    "Accurate explanation consistent with repository "
                    "documentation (intent/purpose)."
                )
            elif is_hypothetical_question:
                parts.append("Coherent engineering reasoning for the hypothetical scenario.")
            else:
                parts.append(dimensions.technical_accuracy.rationale)

            if has_reported:
                parts.append(
                    "Design motivations are recorded as candidate-reported rationale "
                    "rather than code-proven facts."
                )
            if has_unsupp:
                parts.append(
                    "Specific quantitative or uncorroborated claims could not be "
                    "confirmed from retrieved snippets."
                )

        if weaknesses and not discrepancies and not _is_pure_uncertainty(answer.lower()):
            parts.append(f"To strengthen this answer: {weaknesses[0]}")

        feedback = " ".join(p.strip() for p in parts if p and p.strip())
        if not feedback:
            feedback = dimensions.technical_accuracy.rationale

        return (
            list(dict.fromkeys(strengths)),
            list(dict.fromkeys(weaknesses)),
            feedback,
            list(dict.fromkeys(suggestions)),
        )

    def _assess_evaluation_confidence(
        self,
        *,
        cleaned_answer: str,
        normalized_chunks: list[ContextChunkRef],
        active_claims: list[ExtractedClaim],
        verifications: list[ClaimVerification],
        discrepancies: list[DiscrepancyReport],
        dimensions: EvaluationDimensions,
        has_impl_support: bool,
        is_hypothetical_question: bool,
        coexisting_role_deferred: bool,
        relevance_similarity: float | None,
    ) -> tuple[EvaluationConfidence, list[SemanticReviewReason]]:
        """Assess deterministic confidence and record machine-readable semantic-review reasons."""
        reasons: list[SemanticReviewReason] = []
        supported = [v for v in verifications if v.verdict == ClaimVerdict.SUPPORTED]
        contradicted = [v for v in verifications if v.verdict == ClaimVerdict.CONTRADICTED]

        if not normalized_chunks:
            reasons.append(SemanticReviewReason.INSUFFICIENT_REPOSITORY_CONTEXT)
        elif (
            not discrepancies
            and not supported
            and not contradicted
            and all(
                v.evidence_basis in (EvidenceBasis.INSUFFICIENT_EVIDENCE, None)
                for v in verifications
            )
        ):
            reasons.append(SemanticReviewReason.INSUFFICIENT_REPOSITORY_CONTEXT)

        if discrepancies or contradicted:
            reasons.append(SemanticReviewReason.UNRESOLVED_CONTRADICTION)
        if supported and contradicted:
            reasons.append(SemanticReviewReason.MIXED_CORRECT_AND_INCORRECT)
        if coexisting_role_deferred:
            reasons.append(SemanticReviewReason.COEXISTING_TECH_NEEDS_SEMANTIC_CHECK)
            reasons.append(SemanticReviewReason.AMBIGUOUS_CLAIM_SCOPE)
        if any(c.polarity == "negated" or c.is_retracted for c in active_claims) or (
            len(active_claims) > 1 and any(c.polarity == "uncertain" for c in active_claims)
        ):
            reasons.append(SemanticReviewReason.NEGATION_OR_CONTRAST_AMBIGUITY)
        if is_hypothetical_question or any(c.polarity == "conditional" for c in active_claims):
            reasons.append(SemanticReviewReason.HYPOTHETICAL_REASONING)
        if _TRADEOFF_REASONING_RE.search(cleaned_answer.lower()) and not has_impl_support:
            reasons.append(SemanticReviewReason.COMPLEX_ENGINEERING_TRADEOFF)
        if not has_impl_support and supported:
            reasons.append(SemanticReviewReason.WEAK_EVIDENCE_SUPPORT)
        if (
            dimensions.technical_accuracy.score <= 1.5
            and not (bool(active_claims) and all(c.polarity == "uncertain" for c in active_claims))
        ) or (relevance_similarity is not None and 0.18 <= relevance_similarity < 0.28):
            reasons.append(SemanticReviewReason.UNCERTAIN_SEMANTIC_RELEVANCE)

        dedup_reasons = list(dict.fromkeys(reasons))

        review_triggers = {
            SemanticReviewReason.UNRESOLVED_CONTRADICTION,
            SemanticReviewReason.CONFLICTING_EVIDENCE,
            SemanticReviewReason.MIXED_CORRECT_AND_INCORRECT,
            SemanticReviewReason.UNCERTAIN_SEMANTIC_RELEVANCE,
            SemanticReviewReason.NEGATION_OR_CONTRAST_AMBIGUITY,
            SemanticReviewReason.COEXISTING_TECH_NEEDS_SEMANTIC_CHECK,
            SemanticReviewReason.AMBIGUOUS_CLAIM_SCOPE,
        }
        if (
            SemanticReviewReason.INSUFFICIENT_REPOSITORY_CONTEXT in dedup_reasons
            and not discrepancies
            and not supported
            and not (set(dedup_reasons) & review_triggers)
        ):
            status = EvaluationConfidence.INSUFFICIENT_EVIDENCE
        elif set(dedup_reasons) & review_triggers:
            status = EvaluationConfidence.SEMANTIC_REVIEW_REQUIRED
        elif dedup_reasons:
            status = EvaluationConfidence.PARTIAL_CONFIDENCE
        else:
            status = EvaluationConfidence.HIGH_CONFIDENCE

        return status, dedup_reasons

    def _build_empty_answer_result(self) -> EnhancedEvaluationResult:
        """Construct a deterministic evaluation result for empty or whitespace answers."""
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=1.0,
                rationale="Candidate provided no response or whitespace.",
                strengths=[],
                gaps=["Empty answer."],
            ),
            implementation_depth=DimensionScore(
                score=1.0,
                rationale="No implementation content.",
                strengths=[],
                gaps=["No code detail."],
            ),
            architectural_clarity=DimensionScore(
                score=1.0,
                rationale="No architectural content.",
                strengths=[],
                gaps=["No structure."],
            ),
            edge_case_awareness=DimensionScore(
                score=1.0,
                rationale="No edge case content.",
                strengths=[],
                gaps=["No error handling."],
            ),
        )
        return EnhancedEvaluationResult(
            feedback="No answer was provided. Unable to evaluate technical competency.",
            correctness=False,
            strengths=[],
            weaknesses=["No answer submitted."],
            suggested_improvements=["Provide an explanation of the requested component."],
            should_follow_up=True,
            dimensions=dims,
            claims=[],
            verifications=[],
            discrepancies=[],
            grounded_in_evidence=False,
            confidence_score=1.0,
        )


# ---------------------------------------------------------------------------
# MockEvaluator (Test Simulation Harness)
# ---------------------------------------------------------------------------
class MockEvaluator(BaseEvaluator):
    """Deterministic simulation harness for unit tests, offline benchmarks, and CI pipelines.

    LIMITATIONS & SCOPE:
    - This is NOT a production LLM evaluator. It simulates reproducible assessment scenarios
      ('accurate', 'contradicted', 'insufficient_evidence', 'general_knowledge',
      'partially_correct') to verify downstream pipeline logic, state machines, and API endpoints.
    - Does not perform deep semantic parsing of unscripted natural language answers.
    """

    def __init__(
        self,
        scenario: Literal[
            "auto",
            "accurate",
            "contradicted",
            "insufficient_evidence",
            "general_knowledge",
            "partially_correct",
        ] = "auto",
        confidence: float = 1.0,
    ) -> None:
        self.scenario = scenario
        self.confidence = confidence
        self._fallback_evaluator = FactCheckingEvaluator()

    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
    ) -> EnhancedEvaluationResult:
        """Execute simulated evaluation based on the configured test scenario."""
        cleaned_answer = (candidate_answer or "").strip()
        if not cleaned_answer:
            return self._fallback_evaluator.evaluate(
                question, candidate_answer, context_chunks, rubric, claims
            )

        if self.scenario == "auto":
            return self._fallback_evaluator.evaluate(
                question, candidate_answer, context_chunks, rubric, claims
            )

        normalized_chunks = normalize_context_chunks(context_chunks)

        if self.scenario == "accurate":
            return self._mock_accurate_scenario(cleaned_answer, normalized_chunks, claims)
        elif self.scenario == "contradicted":
            return self._mock_contradicted_scenario(cleaned_answer, normalized_chunks, claims)
        elif self.scenario == "insufficient_evidence":
            return self._mock_insufficient_scenario(cleaned_answer, normalized_chunks, claims)
        elif self.scenario == "general_knowledge":
            return self._mock_general_knowledge_scenario(cleaned_answer, claims)
        elif self.scenario == "partially_correct":
            return self._mock_partially_correct_scenario(cleaned_answer, normalized_chunks, claims)
        else:
            return self._fallback_evaluator.evaluate(
                question, candidate_answer, context_chunks, rubric, claims
            )

    def _mock_accurate_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="Repository uses SQLite with WAL mode for checkpoints.",
                category=ClaimCategory.IMPLEMENTATION,
                quote=answer[:60],
            )
        ]
        citations = [EvidenceCitation.from_context_chunk(c) for c in chunks[:1]] if chunks else []
        verifs = [
            ClaimVerification(
                claim_id=c.claim_id,
                verdict=ClaimVerdict.SUPPORTED,
                reasoning="Accurate technical assertion corroborated by repository evidence.",
                citations=citations,
            )
            for c in active_claims
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=4.5,
                rationale="Factual statements corroborated by codebase evidence.",
                strengths=["High technical fidelity to repository code."],
            ),
            implementation_depth=DimensionScore(
                score=4.0,
                rationale="Clear explanation of concrete mechanics.",
                strengths=["Explains underlying state persistence."],
            ),
            architectural_clarity=DimensionScore(
                score=4.5,
                rationale="Well-structured architectural description.",
                strengths=["Clear boundary definitions."],
            ),
            edge_case_awareness=DimensionScore(
                score=3.5,
                rationale="Basic error handling addressed.",
                strengths=["Acknowledges persistence locks."],
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Accurate, well-grounded technical answer.",
            correctness=True,
            strengths=["Grounded in codebase", "Clear architecture"],
            weaknesses=[],
            suggested_improvements=["Discuss high-concurrency contention under heavy load."],
            should_follow_up=False,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[],
            grounded_in_evidence=True,
            confidence_score=self.confidence,
        )

    def _mock_contradicted_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="Repository uses Redis for session storage and caching.",
                category=ClaimCategory.DEPENDENCY,
                quote="we use Redis for caching",
            )
        ]
        citations = [EvidenceCitation.from_context_chunk(c) for c in chunks[:1]] if chunks else []
        discrepancy = DiscrepancyReport(
            discrepancy_id="disc_1",
            claim_id="c1",
            claimed_assertion="Repository uses Redis for session storage.",
            actual_codebase_behavior="Repository uses local SQLite checkpointer.",
            severity=DiscrepancySeverity.CRITICAL,
            evidence_citations=citations,
            explanation="Candidate asserted Redis, but code uses SQLite checkpoints.",
        )
        verifs = [
            ClaimVerification(
                claim_id="c1",
                verdict=ClaimVerdict.CONTRADICTED,
                reasoning=discrepancy.explanation,
                citations=citations,
                contradiction_detail=discrepancy.explanation,
            )
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=1.5,
                rationale="Candidate asserted non-existent Redis dependency contradicted by code.",
                gaps=["Contradicted by repository persistence implementation."],
            ),
            implementation_depth=DimensionScore(
                score=2.0,
                rationale="Mechanics based on inaccurate dependency assumption.",
                gaps=["Inaccurate component dependency."],
            ),
            architectural_clarity=DimensionScore(
                score=2.0,
                rationale="Architectural description conflicts with codebase reality.",
                gaps=["Inaccurate architectural state flow."],
            ),
            edge_case_awareness=DimensionScore(
                score=2.0,
                rationale="Did not accurately address SQLite edge cases.",
                gaps=["Omitted concurrency locking."],
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Answer contains a critical contradiction against the codebase: "
            + discrepancy.explanation,
            correctness=False,
            strengths=["Articulate delivery"],
            weaknesses=["Claimed Redis when repository uses SQLite"],
            suggested_improvements=["Review persistence architecture in checkpointer module."],
            should_follow_up=True,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[discrepancy],
            grounded_in_evidence=False,
            confidence_score=self.confidence,
        )

    def _mock_insufficient_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="The custom billing pipeline uses Stripe webhooks.",
                category=ClaimCategory.DEPENDENCY,
            )
        ]
        verifs = [
            ClaimVerification(
                claim_id=c.claim_id,
                verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                reasoning="Supplied context snippets contain no references to billing or Stripe.",
                citations=[],
            )
            for c in active_claims
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=3.0,
                rationale="Cannot verify billing claims against provided snippets.",
                gaps=["Evidence insufficient to verify."],
            ),
            implementation_depth=DimensionScore(
                score=3.0,
                rationale="Plausible explanation but unverified.",
            ),
            architectural_clarity=DimensionScore(
                score=3.5,
                rationale="Reasonably articulated concepts.",
            ),
            edge_case_awareness=DimensionScore(
                score=3.0,
                rationale="Standard webhook retry mentioned.",
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Explanation seems plausible, but repository evidence was insufficient "
            "to verify the claimed billing implementation.",
            correctness=True,
            strengths=["Clear conceptual explanation"],
            weaknesses=["Unable to verify against provided code chunks"],
            suggested_improvements=["Cite specific repository files or methods."],
            should_follow_up=False,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[],  # Crucial: no discrepancy for insufficient evidence
            grounded_in_evidence=False,
            confidence_score=self.confidence,
        )

    def _mock_general_knowledge_scenario(
        self,
        answer: str,
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="HTTP 404 indicates resource not found in REST APIs.",
                category=ClaimCategory.GENERAL_CONCEPT,
            )
        ]
        verifs = [
            ClaimVerification(
                claim_id=c.claim_id,
                verdict=ClaimVerdict.GENERAL_KNOWLEDGE,
                reasoning="Standard HTTP specification fact; not specific to this repository.",
                citations=[],
            )
            for c in active_claims
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=4.0,
                rationale="Accurate general computer science / HTTP specification fact.",
                strengths=["Sound understanding of standard protocols."],
            ),
            implementation_depth=DimensionScore(
                score=3.0,
                rationale="High-level protocol description.",
            ),
            architectural_clarity=DimensionScore(
                score=3.5,
                rationale="Clear explanation of standard conventions.",
            ),
            edge_case_awareness=DimensionScore(
                score=3.0,
                rationale="Identifies standard error status.",
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Accurate general technical concept. No repository-specific code was cited.",
            correctness=True,
            strengths=["Solid general software engineering knowledge"],
            weaknesses=["Did not reference specific repository implementation"],
            suggested_improvements=["Tie general concepts to repository source code."],
            should_follow_up=False,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[],
            grounded_in_evidence=True,
            confidence_score=self.confidence,
        )

    def _mock_partially_correct_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        citations = [EvidenceCitation.from_context_chunk(c) for c in chunks[:1]] if chunks else []
        c1 = ExtractedClaim(
            claim_id="c1",
            statement="The application uses FastAPI for routing.",
            category=ClaimCategory.DEPENDENCY,
        )
        c2 = ExtractedClaim(
            claim_id="c2",
            statement="It uses Redis cluster for all database persistence.",
            category=ClaimCategory.DEPENDENCY,
        )
        active_claims = claims or [c1, c2]

        v1 = ClaimVerification(
            claim_id="c1",
            verdict=ClaimVerdict.SUPPORTED,
            reasoning="FastAPI routing corroborated by code evidence.",
            citations=citations,
        )
        disc = DiscrepancyReport(
            discrepancy_id="disc_1",
            claim_id="c2",
            claimed_assertion="Uses Redis cluster for all database persistence.",
            actual_codebase_behavior="Uses SQLite for persistence.",
            severity=DiscrepancySeverity.CRITICAL,
            evidence_citations=citations,
            explanation="Claimed Redis for persistence, but codebase uses SQLite.",
        )
        v2 = ClaimVerification(
            claim_id="c2",
            verdict=ClaimVerdict.CONTRADICTED,
            reasoning=disc.explanation,
            citations=citations,
            contradiction_detail=disc.explanation,
        )
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=2.5,
                rationale="Correct about FastAPI, but contradicted on Redis persistence.",
                strengths=["Accurate about web framework."],
                gaps=["Contradicted on database engine."],
            ),
            implementation_depth=DimensionScore(
                score=3.0,
                rationale="Adequate framework detail.",
            ),
            architectural_clarity=DimensionScore(
                score=3.0,
                rationale="Mixed clarity due to incorrect persistence engine.",
            ),
            edge_case_awareness=DimensionScore(
                score=2.5,
                rationale="Did not cover persistence edge cases.",
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Partially correct: accurately noted FastAPI routing, but contradicted "
            "on database persistence (code uses SQLite, not Redis).",
            correctness=False,
            strengths=["Correct framework identification"],
            weaknesses=["Contradiction regarding database layer"],
            suggested_improvements=["Clarify state persistence mechanics in checkpointer."],
            should_follow_up=True,
            dimensions=dims,
            claims=active_claims,
            verifications=[v1, v2],
            discrepancies=[disc],
            grounded_in_evidence=False,
            confidence_score=self.confidence,
        )
