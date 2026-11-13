"""Markdown exporter for GrillMe ComprehensiveReport objects.

Renders post-interview performance reports as clean, readable, GitHub-Flavored
Markdown (GFM) documents with structured tables, evidence citations, code blocks,
and educational remediation guidance.
"""

from backend.app.reporting.models import ComprehensiveReport

# Human-readable display mapping for Phase 4 canonical dimensions
DIMENSION_DISPLAY_NAMES: dict[str, str] = {
    "technical_accuracy": "Technical Accuracy",
    "implementation_depth": "Implementation Depth",
    "architectural_clarity": "Architectural Clarity",
    "edge_case_awareness": "Edge Case Awareness",
}


def _escape_table_cell(text: str) -> str:
    """Escape pipe characters and collapse newlines for GitHub markdown table cells."""
    if not text:
        return ""
    clean = text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()
    return clean


def _sanitize_text(text: str) -> str:
    """Sanitize raw untrusted input against accidental markdown or HTML disruptions."""
    if not text:
        return ""
    # Neutralize script tags while preserving legitimate code punctuation
    clean = text.replace("<script", "&lt;script").replace("</script>", "&lt;/script&gt;")
    return clean.strip()


def export_report_to_markdown(report: ComprehensiveReport) -> str:
    """Export a ComprehensiveReport to a GitHub-Flavored Markdown string."""
    lines: list[str] = []

    # 1. Document Title
    lines.append(f"# Technical Interview Performance Report: {report.repo_id}")
    lines.append("")

    # 2. Session Overview
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- **Interview ID:** `{report.interview_id}`")
    lines.append(f"- **Repository:** `{report.repo_id}`")
    cand = report.candidate_id or "Anonymous Candidate"
    lines.append(f"- **Candidate:** {cand}")
    lines.append(f"- **Date Completed:** {report.completed_at}")
    lines.append(f"- **Total Turns Evaluated:** {report.total_turns}")
    band_name = report.performance_band.value.capitalize()
    lines.append(
        f"- **Overall Performance:** **{report.overall_score:.1f} / 10.0** ({band_name})"
    )
    lines.append("")

    # 3. Executive Summary
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"> {_sanitize_text(report.executive_summary)}")
    lines.append("")

    # 4. Core Dimension Breakdown
    lines.append("## Core Dimension Breakdown")
    lines.append("")
    if report.dimensional_breakdown:
        lines.append("| Rubric Dimension | Score (1-5) | Score (0-10) | Strengths | Gaps |")
        lines.append("| :--- | :---: | :---: | :--- | :--- |")
        for dim in report.dimensional_breakdown:
            name = DIMENSION_DISPLAY_NAMES.get(dim.dimension_name, dim.dimension_name)
            str_list = "; ".join(dim.top_strengths) if dim.top_strengths else "—"
            gap_list = "; ".join(dim.common_gaps) if dim.common_gaps else "—"
            row = (
                f"| **{name}** | {dim.average_score:.1f} | {dim.ten_scale_score:.1f} | "
                f"{_escape_table_cell(str_list)} | {_escape_table_cell(gap_list)} |"
            )
            lines.append(row)
        lines.append("")
    else:
        lines.append("*No dimensional breakdown data available.*")
        lines.append("")

    # 5. Topic Performance
    lines.append("## Topic Performance")
    lines.append("")
    if report.topic_breakdowns:
        lines.append("| Topic / Module | Turns | Average Score | Status | Key Observations |")
        lines.append("| :--- | :---: | :---: | :---: | :--- |")
        for top in report.topic_breakdowns:
            status_tag = "**Proficient**" if top.status == "proficient" else "*Needs Work*"
            obs_parts: list[str] = []
            if top.strengths:
                obs_parts.append(f"Strengths: {'; '.join(top.strengths)}")
            if top.weaknesses:
                obs_parts.append(f"Gaps: {'; '.join(top.weaknesses)}")
            obs = " | ".join(obs_parts) if obs_parts else "—"
            row = (
                f"| **{_escape_table_cell(top.topic_name)}** | {top.turns_count} | "
                f"{top.average_score:.1f} / 10 | {status_tag} | {_escape_table_cell(obs)} |"
            )
            lines.append(row)
        lines.append("")
    else:
        lines.append("*No topic evaluations recorded.*")
        lines.append("")

    # 6. Strengths & Critical Growth Areas
    lines.append("## Key Technical Strengths")
    lines.append("")
    if report.key_strengths:
        for s in report.key_strengths:
            lines.append(f"- {_sanitize_text(s)}")
        lines.append("")
    else:
        lines.append("*No specific strengths noted.*")
        lines.append("")

    lines.append("## Critical Areas for Growth")
    lines.append("")
    if report.critical_growth_areas:
        for g in report.critical_growth_areas:
            lines.append(f"- {_sanitize_text(g)}")
        lines.append("")
    else:
        lines.append("*No critical growth areas identified.*")
        lines.append("")

    # 7. Ground-Truth Codebase Evidence Highlights
    lines.append("## Codebase Evidence Highlights")
    lines.append("")
    if report.evidence_highlights:
        for idx, hl in enumerate(report.evidence_highlights, 1):
            verdict_badge = hl.verdict.value.upper()
            line_str = (
                f" (lines {hl.start_line}-{hl.end_line})"
                if hl.start_line and hl.end_line else ""
            )
            sym_part = f"`{hl.symbol_name}` in " if hl.symbol_name else ""
            lines.append(
                f"### Evidence #{idx}: [{verdict_badge}] {sym_part}`{hl.file_path}`{line_str}"
            )
            lines.append("")
            lines.append(f"- **Claim / Observation:** \"{_sanitize_text(hl.claim_quote)}\"")
            lines.append(f"- **Verification Analysis:** {_sanitize_text(hl.explanation)}")
            if hl.snippet:
                lines.append("")
                lines.append("```")
                lines.append(hl.snippet.strip())
                lines.append("```")
            lines.append("")
    else:
        lines.append("*No specific code citations recorded for this interview session.*")
        lines.append("")

    # 8. Codebase Discrepancies & Educational Explanations
    lines.append("## Codebase Discrepancies & Reality Explanations")
    lines.append("")
    if report.discrepancy_explanations:
        for idx, disc in enumerate(report.discrepancy_explanations, 1):
            sev_badge = disc.severity.value.upper()
            lines.append(f"### Discrepancy #{idx}: {disc.topic} [Severity: {sev_badge}]")
            lines.append("")
            lines.append(
                f"- **Candidate Assertion:** \"{_sanitize_text(disc.candidate_assertion)}\""
            )
            lines.append(
                f"- **Actual Codebase Reality:** {_sanitize_text(disc.codebase_reality)}"
            )
            citation_file = disc.citation.file_path
            citation_lines = (
                f" (lines {disc.citation.start_line}-{disc.citation.end_line})"
                if disc.citation.start_line and disc.citation.end_line else ""
            )
            lines.append(
                f"- **Code Citation:** `{citation_file}`{citation_lines}"
            )
            lines.append(
                f"- **Technical Explanation:** {_sanitize_text(disc.conceptual_explanation)}"
            )
            lines.append(
                f"- **Recommended Study:** {_sanitize_text(disc.remediation_advice)}"
            )
            lines.append("")
    else:
        lines.append(
            "*No factual codebase contradictions were detected during this interview.*"
        )
        lines.append("")

    # 9. Targeted Retry Practice Questions
    lines.append("## Targeted Practice & Retry Questions")
    lines.append("")
    if report.retry_questions:
        for idx, rq in enumerate(report.retry_questions, 1):
            diff_badge = rq.difficulty.capitalize()
            lines.append(
                f"### Question {idx} [{diff_badge}] — {rq.topic}"
            )
            lines.append("")
            lines.append(f"- **Target Weakness:** {_sanitize_text(rq.target_weakness)}")
            lines.append(f"- **Interview Prompt:** {_sanitize_text(rq.prompt)}")
            lines.append(f"- **Hint:** {_sanitize_text(rq.hint)}")
            if rq.code_reference_file:
                lines.append(f"- **Reference File:** `{rq.code_reference_file}`")
            lines.append("")
    else:
        lines.append(
            "*Candidate demonstrated proficient understanding across all topics. "
            "No retry questions required.*"
        )
        lines.append("")

    # 10. Actionable Recommendations
    lines.append("## Actionable Recommendations")
    lines.append("")
    if report.actionable_recommendations:
        for idx, rec in enumerate(report.actionable_recommendations, 1):
            lines.append(f"{idx}. {_sanitize_text(rec)}")
        lines.append("")
    else:
        lines.append("1. Continue contributing to repository features and design reviews.")
        lines.append("")

    # 11. Question-by-Question Scorecard
    lines.append("## Turn-by-Turn Scorecards")
    lines.append("")
    if report.turn_scorecards:
        for sc in report.turn_scorecards:
            fu_tag = " (Follow-up)" if sc.is_follow_up else ""
            lines.append(
                f"### Turn #{sc.turn_index + 1}: {sc.topic}{fu_tag} — "
                f"Score: {sc.overall_score:.1f}/10"
            )
            lines.append("")
            lines.append(f"- **Question:** {_sanitize_text(sc.question)}")
            ans_clean = _sanitize_text(sc.candidate_answer_excerpt)
            lines.append(f"- **Candidate Answer:** \"{ans_clean}\"")
            if sc.key_strengths:
                lines.append(f"- **Observed Strengths:** {'; '.join(sc.key_strengths)}")
            if sc.key_gaps:
                lines.append(f"- **Observed Gaps:** {'; '.join(sc.key_gaps)}")
            lines.append("")
    else:
        lines.append("*No turn scorecards recorded.*")
        lines.append("")

    return "\n".join(lines)
