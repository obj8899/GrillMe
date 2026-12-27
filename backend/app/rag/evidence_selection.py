"""Evidence reranking, import-stub filtering, and file-diversity selection helpers."""

import re
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

T = TypeVar("T")

_DOC_EXTENSIONS = (".md", ".txt", ".rst")
_DOC_BASENAMES = frozenset({"readme", "agents", "claude", "project_log", "changelog", "license"})
_MENTIONED_PATH_RE = re.compile(
    r"(?:`([a-zA-Z0-9_.\[\]/-]+\.[a-zA-Z0-9]{1,8})`|(?<![a-zA-Z0-9_./])"
    r"([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.\[\]-]+)+\.[a-zA-Z0-9]{1,8}))"
)
_PURPOSE_INTENT_RE = re.compile(
    r"\b(?:purpose|problem|challenges?|led you to build|why did you build|why was|"
    r"intended users|primary users|target users|target audience|motivation|main value)\b",
    re.IGNORECASE,
)


def _get_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def is_doc_file(file_path: str) -> bool:
    """Return True if the file is Markdown or narrative documentation rather than code."""
    norm = (file_path or "").replace("\\", "/").strip().lower()
    if not norm:
        return False
    if norm.endswith(_DOC_EXTENSIONS):
        return True
    base = norm.rsplit("/", 1)[-1].split(".")[0]
    return base in _DOC_BASENAMES


def is_test_file(file_path: str) -> bool:
    """Return True if file_path belongs to a test suite or test helper."""
    norm = (file_path or "").replace("\\", "/").strip().lower()
    if not norm:
        return False
    base = norm.rsplit("/", 1)[-1]
    return (
        "/tests/" in f"/{norm}"
        or "/__tests__/" in f"/{norm}"
        or base.startswith("test_")
        or ".test." in base
        or ".spec." in base
    )


def is_import_only_chunk(
    content: str,
    symbol_name: str | None = None,
    file_path: str = "",
) -> bool:
    """Return True if a code chunk contains only imports, directives, or blank headers."""
    if is_doc_file(file_path):
        return False
    if symbol_name and str(symbol_name).strip():
        return False

    raw_lines = [ln.strip() for ln in (content or "").splitlines() if ln.strip()]
    if not raw_lines:
        return True

    meaningful_logic_lines = 0
    import_like_lines = 0
    in_block_comment = False

    for ln in raw_lines:
        if ln.startswith("/*"):
            in_block_comment = not ln.endswith("*/")
            continue
        if in_block_comment:
            if "*/" in ln:
                in_block_comment = False
            continue
        if ln.startswith(("//", "#", "*")):
            continue
        if ln.startswith(('"""', "'''")):
            continue
        if ln in ('"use client";', "'use client';", '"use server";', "'use server';"):
            import_like_lines += 1
            continue
        if ln.startswith(("import ", "import{", "from ")) or re.match(
            r"^(?:const|let|var)\s+\w+\s*=\s*require\(", ln
        ):
            import_like_lines += 1
            continue
        meaningful_logic_lines += 1

    return import_like_lines > 0 and meaningful_logic_lines <= 1


def extract_mentioned_file_paths(text: str) -> list[str]:
    """Extract repository-style relative file paths mentioned inside text."""
    seen: list[str] = []
    for m in _MENTIONED_PATH_RE.finditer(text or ""):
        raw = (m.group(1) or m.group(2) or "").strip().replace("\\", "/").lstrip("./")
        if raw and "/" in raw and raw not in seen:
            seen.append(raw)
    return seen


def infer_retrieval_intent(
    question_text: str,
    stage: str | None = None,
    investigation_angle: str | None = None,
) -> Literal["purpose", "code"]:
    """Determine whether retrieval should favor project docs ('purpose') or source code ('code')."""
    stage_low = (stage or "").lower()
    angle_low = (investigation_angle or "").lower()
    if stage_low == "stage_1_project_understanding" or angle_low == "purpose_and_value":
        return "purpose"
    if _PURPOSE_INTENT_RE.search(question_text or "") and stage_low in (
        "",
        "stage_1_project_understanding",
    ):
        return "purpose"
    return "code"


def select_diverse_evidence(
    candidates: Sequence[T],
    *,
    query_text: str = "",
    answer_text: str = "",
    stage: str | None = None,
    investigation_angle: str | None = None,
    target_modules: Sequence[str] | None = None,
    max_results: int = 5,
) -> list[T]:
    """Rerank and diversify retrieved chunks to prioritize substantive evidence.

    Prevents duplicate README.md chunks and 2-5 line import headers from crowding out
    relevant implementation handlers, classes, and domain modules.
    """
    if not candidates or max_results <= 0:
        return []

    intent = infer_retrieval_intent(
        query_text, stage=stage, investigation_angle=investigation_angle
    )
    combined_text = f"{query_text}\n{answer_text}"
    combined_low = combined_text.lower()
    mentioned_paths = {p.lower() for p in extract_mentioned_file_paths(combined_text)}
    target_set = {m.replace("\\", "/").lstrip("./").lower() for m in (target_modules or []) if m}
    wants_tests = bool(re.search(r"\b(?:test|tests|pytest|vitest|unit test)\b", combined_low))
    query_tokens = {
        tok
        for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", combined_low)
        if tok
        not in {
            "what",
            "does",
            "this",
            "that",
            "with",
            "from",
            "into",
            "your",
            "about",
            "when",
            "where",
            "which",
            "would",
            "could",
            "explain",
            "describe",
            "because",
            "between",
            "across",
            "rather",
            "than",
            "their",
            "there",
            "these",
            "those",
        }
    }

    deduped: list[T] = []
    seen_spans: set[tuple[str, Any, Any, str]] = set()
    for item in candidates:
        fp = str(_get_field(item, "file_path", "") or "").replace("\\", "/")
        s_line = _get_field(item, "start_line")
        e_line = _get_field(item, "end_line")
        sym = str(_get_field(item, "symbol_name", "") or "")
        span_key = (fp.lower(), s_line, e_line, sym.lower())
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)
        deduped.append(item)

    scored: list[tuple[float, int, bool, bool, T]] = []
    for idx, item in enumerate(deduped):
        fp = str(_get_field(item, "file_path", "") or "").replace("\\", "/").lstrip("./")
        fp_low = fp.lower()
        sym = str(_get_field(item, "symbol_name", "") or "")
        sym_low = sym.lower()
        content = str(_get_field(item, "content", "") or "")
        chunk_type = str(_get_field(item, "chunk_type", "") or "").lower()
        base_score = float(_get_field(item, "score", 0.0) or 0.0)

        doc_flag = is_doc_file(fp)
        test_flag = is_test_file(fp)
        import_only = is_import_only_chunk(content, symbol_name=sym, file_path=fp)

        adj = base_score

        if fp_low in mentioned_paths or fp_low in target_set:
            adj += 0.40
        elif any(fp_low.endswith(f"/{mp}") or mp.endswith(f"/{fp_low}") for mp in mentioned_paths):
            adj += 0.25

        if sym_low and len(sym_low) >= 4 and sym_low in combined_low:
            adj += 0.25

        if query_tokens:
            content_low = content.lower()
            hits = sum(1 for t in query_tokens if t in content_low or t in fp_low)
            adj += min(0.18, hits * 0.03)

        if import_only:
            adj -= 0.45
        elif not doc_flag and (chunk_type in ("function", "class", "method") or sym_low):
            adj += 0.15

        if intent == "purpose":
            if doc_flag:
                adj += 0.12
        else:
            if doc_flag:
                adj -= 0.30
            if test_flag and not wants_tests:
                adj -= 0.18

        scored.append((adj, -idx, doc_flag, import_only, item))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    has_non_doc_code = any((not doc_f) and (not imp_f) for _, _, doc_f, imp_f, _ in scored)
    doc_cap = 2 if intent == "purpose" else (1 if has_non_doc_code else 2)

    selected: list[T] = []
    selected_ids: set[int] = set()
    file_counts: dict[str, int] = {}
    doc_count = 0

    # Pass 1: maximize unique file coverage, skipping import-only when code exists
    for _, neg_idx, doc_f, imp_f, item in scored:
        if len(selected) >= max_results:
            break
        if imp_f and has_non_doc_code:
            continue
        fp_key = str(_get_field(item, "file_path", "") or "").lower()
        if doc_f and doc_count >= doc_cap:
            continue
        if file_counts.get(fp_key, 0) >= 1:
            continue
        selected.append(item)
        selected_ids.add(neg_idx)
        file_counts[fp_key] = file_counts.get(fp_key, 0) + 1
        if doc_f:
            doc_count += 1

    # Pass 2: fill remaining slots up to max 2 per file, avoiding import-only when code exists
    for _, neg_idx, doc_f, imp_f, item in scored:
        if len(selected) >= max_results:
            break
        if neg_idx in selected_ids:
            continue
        if imp_f and has_non_doc_code:
            continue
        fp_key = str(_get_field(item, "file_path", "") or "").lower()
        if doc_f and doc_count >= doc_cap:
            continue
        if file_counts.get(fp_key, 0) >= 2:
            continue
        selected.append(item)
        selected_ids.add(neg_idx)
        file_counts[fp_key] = file_counts.get(fp_key, 0) + 1
        if doc_f:
            doc_count += 1

    # Pass 3: fill leftover non-doc slots (respecting doc_cap when code exists)
    for _, neg_idx, doc_f, _, item in scored:
        if len(selected) >= max_results:
            break
        if neg_idx in selected_ids:
            continue
        if doc_f and has_non_doc_code and doc_count >= doc_cap:
            continue
        selected.append(item)
        selected_ids.add(neg_idx)
        if doc_f:
            doc_count += 1

    return selected
