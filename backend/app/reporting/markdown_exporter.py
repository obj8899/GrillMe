"""Markdown exporter for GrillMe ComprehensiveReport objects.

Renders post-interview performance reports as clean, readable, GitHub-Flavored
Markdown (GFM) documents with structured tables, evidence citations, adaptive
code blocks, full untruncated answers, and personalized technical coaching.
"""

import re

from backend.app.reporting.models import ComprehensiveReport

# Human-readable display mapping for Phase 4/8B canonical dimensions
DIMENSION_DISPLAY_NAMES: dict[str, str] = {
    "technical_accuracy": "Technical Accuracy",
    "implementation_depth": "Implementation Depth",
    "architectural_clarity": "Architectural Clarity",
    "edge_case_awareness": "Edge Case Awareness",
}

_EVIDENCE_BASIS_LABELS: dict[str, str] = {
    "verified_implementation": "Verified Implementation",
    "documented": "Documented",
    "reasonable_inference": "Reasonable Inference",
    "candidate_reported": "Candidate-Reported",
    "insufficient_evidence": "Insufficient Evidence",
    "unsupported": "Unsupported",
    "contradicted": "Contradicted",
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
    clean = (
        text.replace("<script", "&lt;script")
        .replace("</script>", "&lt;/script&gt;")
        .replace("<iframe", "&lt;iframe")
        .replace("</iframe>", "&lt;/iframe&gt;")
    )
    clean = re.sub(r"(?<!\.)\.\.(?!\.)", ".", clean)
    return clean.strip()


def _join_prose_items(items: list[str]) -> str:
    """Join prose bullet fragments cleanly without awkward '.;' punctuation."""
    cleaned = [_sanitize_text(i).rstrip(" ;.") for i in items if i and i.strip()]
    return "; ".join(cleaned)


def _adaptive_code_fence(code: str) -> str:
    """Select a Markdown code fence longer than any backtick run inside code."""
    runs = re.findall(r"`+", code or "")
    max_len = max((len(r) for r in runs), default=0)
    return "`" * max(3, max_len + 1)


def _format_multiline_blockquote(text: str) -> list[str]:
    """Render potentially multi-line Unicode answer text safely as a Markdown blockquote."""
    cleaned = _sanitize_text(text)
    if not cleaned:
        return ["> *(No candidate answer recorded)*"]
    return [f"> {line}" if line.strip() else ">" for line in cleaned.splitlines()]


def export_report_to_markdown(report: ComprehensiveReport) -> str:
    """Export a ComprehensiveReport to a GitHub-Flavored Markdown string."""
    lines: list[str] = []

    # 1. Document Title & Session Overview
    lines.append(f"# Technical Interview Performance Report: {report.repo_id}")
    lines.append("")

    lines.append("## Overview")
    lines.append("")
    lines.append(f"- **Interview ID:** `{report.interview_id}`")
    lines.append(f"- **Repository:** `{report.repo_id}`")
    cand = report.candidate_id or "Anonymous Candidate"
    lines.append(f"- **Candidate:** {_sanitize_text(cand)}")
    lines.append(
        f"- **Interview Track / Difficulty:** {report.interview_type} / {report.difficulty}"
    )
    lines.append(f"- **Date Completed:** {report.completed_at}")
    if report.primary_questions_count or report.follow_up_questions_count:
        lines.append(
            f"- **Questions Evaluated:** {report.total_turns} total "
            f"({report.primary_questions_count} primary, "
            f"{report.follow_up_questions_count} follow-up)"
        )
    else:
        lines.append(f"- **Total Turns Evaluated:** {report.total_turns}")
    if report.repository_version:
        fp = report.repository_version.get("index_fingerprint") or report.repository_version.get(
            "content_hash"
        )
        sha = report.repository_version.get("commit_sha")
        ver_parts = [p for p in (sha, f"fp:{str(fp)[:12]}" if fp else None) if p]
        if ver_parts:
            lines.append(f"- **Repository Version:** `{', '.join(ver_parts)}`")
    band_name = report.performance_band.value.capitalize()
    lines.append(f"- **Overall Performance:** **{report.overall_score:.1f} / 10.0** ({band_name})")
    lines.append("")

    # 2. Executive Summary & Structured Assessment
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"> {_sanitize_text(report.executive_summary)}")
    lines.append("")
    if report.executive_assessment is not None:
        ea = report.executive_assessment
        lines.append("### Executive Coaching Assessment")
        lines.append("")
        if ea.project_purpose:
            lines.append(f"- **Project Purpose:** {_sanitize_text(ea.project_purpose)}")
        if ea.top_improvement_opportunity:
            opp_clean = _sanitize_text(ea.top_improvement_opportunity)
            lines.append(f"- **Top Improvement Opportunity:** {opp_clean}")
        if ea.recommended_next_priority:
            lines.append(
                f"- **Recommended Next Priority:** {_sanitize_text(ea.recommended_next_priority)}"
            )
        if ea.coverage_limitations:
            lines.append("- **Assessment Scope Limitations:**")
            for lim in ea.coverage_limitations:
                lines.append(f"  - {_sanitize_text(lim)}")
        lines.append("")

    # 3. Core Dimension Breakdown
    lines.append("## Core Dimension Breakdown")
    lines.append("")
    if report.dimensional_breakdown:
        lines.append("| Rubric Dimension | Score (1-5) | Score (0-10) | Strengths | Gaps |")
        lines.append("| :--- | :---: | :---: | :--- | :--- |")
        for dim in report.dimensional_breakdown:
            name = DIMENSION_DISPLAY_NAMES.get(dim.dimension_name, dim.dimension_name)
            if not dim.applicable:
                lines.append(
                    f"| **{name}** | Not Assessed | Not Assessed | "
                    "Not applicable to asked questions | — |"
                )
                continue
            str_list = _join_prose_items(dim.top_strengths) if dim.top_strengths else "—"
            gap_list = _join_prose_items(dim.common_gaps) if dim.common_gaps else "—"
            row = (
                f"| **{name}** | {dim.average_score:.1f} | {dim.ten_scale_score:.1f} | "
                f"{_escape_table_cell(str_list)} | {_escape_table_cell(gap_list)} |"
            )
            lines.append(row)
        lines.append("")
    else:
        lines.append("*No dimensional breakdown data available.*")
        lines.append("")

    # 4. Topic Performance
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

    # 5. Interview Coverage Summary (5-Stage Hybrid Methodology)
    if report.coverage_analysis is not None:
        cov = report.coverage_analysis
        lines.append("## Interview Coverage Summary")
        lines.append("")
        if cov.session_completion_summary:
            lines.append(
                f"- **Session Completion:** {_sanitize_text(cov.session_completion_summary)}"
            )
        if cov.coverage_note:
            lines.append(
                f"- **Blueprint Coverage vs. Mastery:** {_sanitize_text(cov.coverage_note)}"
            )
        lines.append("")
        if cov.stages:
            lines.append(
                "| Interview Stage | Planned | Explored | Understood | Untested | Status |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for st in cov.stages:
                lines.append(
                    f"| **{_escape_table_cell(st.stage_name)}** | "
                    f"{st.total_planned_concepts} | {st.explored_concepts} | "
                    f"{st.understood_concepts} | {st.untested_concepts} | "
                    f"{_escape_table_cell(st.coverage_status.replace('_', ' ').title())} |"
                )
            lines.append("")
        if cov.untested_concepts:
            lines.append(
                f"- **Untested Planned Concepts ({cov.untested_concepts_count}):** "
                + "; ".join(_sanitize_text(c) for c in cov.untested_concepts)
            )
            lines.append("")

    # 6. Technical Strengths & Priority Knowledge Gaps
    lines.append("## Key Technical Strengths")
    lines.append("")
    if report.concept_strengths:
        for cs in report.concept_strengths:
            ev_txt = f" ({', '.join(cs.evidence_references)})" if cs.evidence_references else ""
            lines.append(
                f"- **{_sanitize_text(cs.concept_name)}** [{cs.stage}]: "
                f"{_sanitize_text(cs.summary)}{ev_txt}"
            )
        lines.append("")
    elif report.key_strengths:
        for s in report.key_strengths:
            lines.append(f"- {_sanitize_text(s)}")
        lines.append("")
    else:
        lines.append("*No specific strengths noted.*")
        lines.append("")

    lines.append("## Critical Areas for Growth")
    lines.append("")
    if report.concept_gaps:
        for cg in report.concept_gaps:
            ev_txt = (
                f" (Files: {', '.join(cg.supporting_modules)})" if cg.supporting_modules else ""
            )
            lines.append(
                f"- **{_sanitize_text(cg.concept_name)}** [{cg.stage}]: "
                f"{_sanitize_text(cg.summary)}{ev_txt}"
            )
        lines.append("")
    elif report.critical_growth_areas:
        for g in report.critical_growth_areas:
            lines.append(f"- {_sanitize_text(g)}")
        lines.append("")
    else:
        lines.append("*No critical growth areas identified.*")
        lines.append("")

    # 7. Referenced Repository Evidence Highlights
    lines.append("## Codebase Evidence Highlights")
    lines.append("")
    if report.evidence_highlights:
        for idx, hl in enumerate(report.evidence_highlights, 1):
            verdict_badge = hl.verdict.value.upper()
            line_str = (
                f" (lines {hl.start_line}-{hl.end_line})" if hl.start_line and hl.end_line else ""
            )
            sym_part = f"`{hl.symbol_name}` in " if hl.symbol_name else ""
            lines.append(
                f"### Evidence #{idx}: [{verdict_badge}] {sym_part}`{hl.file_path}`{line_str}"
            )
            lines.append("")
            lines.append(f'- **Claim / Observation:** "{_sanitize_text(hl.claim_quote)}"')
            lines.append(f"- **Verification Analysis:** {_sanitize_text(hl.explanation)}")
            if hl.snippet:
                clean_snip = hl.snippet.strip()
                fence = _adaptive_code_fence(clean_snip)
                lines.append("")
                lines.append(fence)
                lines.append(clean_snip)
                lines.append(fence)
            lines.append("")
    else:
        lines.append("*No specific code citations recorded for this interview session.*")
        lines.append("")

    # 8. Claim Verification & Discrepancy Analysis
    lines.append("## Codebase Discrepancies & Reality Explanations")
    lines.append("")
    if report.discrepancy_explanations:
        for idx, disc in enumerate(report.discrepancy_explanations, 1):
            sev_badge = disc.severity.value.upper()
            res_badge = " [RESOLVED IN FOLLOW-UP]" if disc.is_resolved else ""
            lines.append(f"### Discrepancy #{idx}: {disc.topic} [Severity: {sev_badge}]{res_badge}")
            lines.append("")
            lines.append(f'- **Candidate Assertion:** "{_sanitize_text(disc.candidate_assertion)}"')
            lines.append(f"- **Actual Codebase Reality:** {_sanitize_text(disc.codebase_reality)}")
            citation_file = disc.citation.file_path
            citation_lines = (
                f" (lines {disc.citation.start_line}-{disc.citation.end_line})"
                if disc.citation.start_line and disc.citation.end_line
                else ""
            )
            lines.append(f"- **Code Citation:** `{citation_file}`{citation_lines}")
            lines.append(
                f"- **Technical Explanation:** {_sanitize_text(disc.conceptual_explanation)}"
            )
            if disc.resolution_note:
                lines.append(f"- **Resolution Status:** {_sanitize_text(disc.resolution_note)}")
            lines.append(f"- **Recommended Study:** {_sanitize_text(disc.remediation_advice)}")
            lines.append("")
    else:
        lines.append("*No factual codebase contradictions were detected during this interview.*")
        lines.append("")

    if report.claim_reviews:
        lines.append("### Epistemic Claim Verification Summary")
        lines.append("")
        lines.append("| Turn | Claim | Classification | Explanation | Evidence |")
        lines.append("| :---: | :--- | :--- | :--- | :--- |")
        for cr in report.claim_reviews:
            basis_label = _EVIDENCE_BASIS_LABELS.get(cr.evidence_basis, cr.evidence_basis)
            if cr.is_retracted_or_resolved:
                basis_label = f"{basis_label} (Resolved)"
            ev_txt = ", ".join(cr.evidence_references) if cr.evidence_references else "—"
            exp_txt = _sanitize_text(cr.explanation)
            if cr.historical_evidence_basis and cr.historical_evidence_basis != cr.evidence_basis:
                hist_label = _EVIDENCE_BASIS_LABELS.get(
                    cr.historical_evidence_basis, cr.historical_evidence_basis
                )
                exp_txt = (
                    f"{exp_txt} (Historical upstream evaluation: {hist_label}; "
                    "official score preserved.)"
                )
            lines.append(
                f"| #{cr.turn_number} | {_escape_table_cell(_sanitize_text(cr.statement))} | "
                f"{_escape_table_cell(basis_label)} | "
                f"{_escape_table_cell(exp_txt)} | "
                f"{_escape_table_cell(ev_txt)} |"
            )
        lines.append("")

    # 9. Targeted Practice & Retry Questions
    lines.append("## Targeted Practice & Retry Questions")
    lines.append("")
    if report.retry_questions:
        for idx, rq in enumerate(report.retry_questions, 1):
            diff_badge = rq.difficulty.capitalize()
            ext_tag = " (Extension)" if rq.is_extension_question else ""
            lines.append(f"### Question {idx} [{diff_badge}]{ext_tag} — {rq.topic}")
            lines.append("")
            lines.append(f"- **Target Weakness:** {_sanitize_text(rq.target_weakness)}")
            if rq.reason_for_retry:
                lines.append(f"- **Coaching Reason:** {_sanitize_text(rq.reason_for_retry)}")
            lines.append(f"- **Interview Prompt:** {_sanitize_text(rq.prompt)}")
            if rq.expected_learning_objective:
                lines.append(
                    f"- **Expected Objective:** {_sanitize_text(rq.expected_learning_objective)}"
                )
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

    # 10. Personalized Revision Roadmap & Actionable Recommendations
    if report.revision_roadmap:
        lines.append("## Personalized Revision Roadmap")
        lines.append("")
        for item in report.revision_roadmap:
            files_txt = (
                ", ".join(f"`{f}`" for f in item.target_files_or_modules)
                if item.target_files_or_modules
                else "See referenced turn context"
            )
            lines.append(f"### Priority {item.priority}: {_sanitize_text(item.topic_or_concept)}")
            lines.append("")
            lines.append(f"- **Why It Matters:** {_sanitize_text(item.why_it_matters)}")
            lines.append(f"- **Target Files / Modules:** {files_txt}")
            practice_clean = _sanitize_text(item.what_to_review_and_practice)
            lines.append(f"- **What to Review & Practice:** {practice_clean}")
            if item.verification_goal:
                lines.append(f"- **Verification Goal:** {_sanitize_text(item.verification_goal)}")
            lines.append("")

    lines.append("## Actionable Recommendations")
    lines.append("")
    if report.actionable_recommendations:
        for idx, rec in enumerate(report.actionable_recommendations, 1):
            lines.append(f"{idx}. {_sanitize_text(rec)}")
        lines.append("")
    else:
        lines.append("1. Continue contributing to repository features and design reviews.")
        lines.append("")

    # 11. Question-by-Question Coaching & Full Turn Scorecards
    lines.append("## Turn-by-Turn Scorecards")
    lines.append("")
    if report.turn_scorecards:
        has_dup_turns = len({s.turn_index for s in report.turn_scorecards}) < len(
            report.turn_scorecards
        )
        for seq_idx, sc in enumerate(report.turn_scorecards, 1):
            fu_tag = " (Follow-up)" if sc.is_follow_up else ""
            qid_prefix = f"[{sc.question_id}] " if sc.question_id else ""
            display_num = seq_idx if has_dup_turns else (sc.turn_index + 1)
            lines.append(
                f"### Turn #{display_num}: {qid_prefix}{sc.topic}{fu_tag} — "
                f"Score: {sc.overall_score:.1f}/10"
            )
            lines.append("")
            if sc.applicable_dimensions:
                app_labels = [DIMENSION_DISPLAY_NAMES.get(d, d) for d in sc.applicable_dimensions]
                lines.append(f"- **Applicable Rubric Dimensions:** {', '.join(app_labels)}")
            lines.append(f"- **Question:** {_sanitize_text(sc.question)}")

            # Preserve full untruncated candidate answer cleanly
            answer_text = sc.full_candidate_answer or sc.candidate_answer_excerpt
            lines.append("- **Candidate Answer:**")
            lines.append("")
            lines.extend(_format_multiline_blockquote(answer_text))
            lines.append("")

            strengths_to_show = sc.explained_correctly or sc.key_strengths
            if strengths_to_show:
                lines.append(f"- **Explained Correctly:** {_join_prose_items(strengths_to_show)}")
            gaps_to_show = sc.missing_reasoning or sc.key_gaps
            if gaps_to_show:
                lines.append(f"- **Missing Reasoning / Gaps:** {_join_prose_items(gaps_to_show)}")
            if sc.incorrect_statements:
                lines.append(
                    f"- **Incorrect Statements:** {_join_prose_items(sc.incorrect_statements)}"
                )
            if sc.unsupported_claims:
                unsup_txt = _join_prose_items(sc.unsupported_claims)
                lines.append(f"- **Unsupported Technical Claims:** {unsup_txt}")
            if sc.relevant_evidence:
                lines.append(f"- **Relevant Evidence:** {', '.join(sc.relevant_evidence)}")
            if sc.recommended_improvement:
                rec_c = _sanitize_text(sc.recommended_improvement)
                lines.append(f"- **Recommended Improvement:** {rec_c}")
            if sc.related_concepts_to_revise:
                joined_r = ", ".join(_sanitize_text(r) for r in sc.related_concepts_to_revise)
                lines.append(f"- **Related Concepts to Revise:** {joined_r}")
            if sc.suggested_answer_outline is not None:
                out = sc.suggested_answer_outline
                lines.append("")
                lines.append("#### Suggested Answer Outline")
                lines.append("")
                if out.core_point:
                    lines.append(f"- **Core Point:** {_sanitize_text(out.core_point)}")
                if out.supporting_repository_evidence:
                    supp_ev = ", ".join(out.supporting_repository_evidence)
                    lines.append(f"- **Supporting Repository Evidence:** {supp_ev}")
                if out.technical_explanation:
                    tech_exp = _sanitize_text(out.technical_explanation)
                    lines.append(f"- **Technical Explanation:** {tech_exp}")
                if out.relevant_engineering_tradeoff:
                    rel_to = _sanitize_text(out.relevant_engineering_tradeoff)
                    lines.append(f"- **Relevant Engineering Trade-off:** {rel_to}")
                if out.important_limitation:
                    imp_lim = _sanitize_text(out.important_limitation)
                    lines.append(f"- **Important Limitation:** {imp_lim}")
                if out.illustrative_example_answer and out.evidence_sufficient_for_example:
                    ex_ans = _sanitize_text(out.illustrative_example_answer)
                    lines.append(f"- **Illustrative Example Answer (Coaching Sample):** {ex_ans}")
                if out.outline_note:
                    lines.append(f"- **Grounding Note:** {_sanitize_text(out.outline_note)}")
            lines.append("")
    else:
        lines.append("*No turn scorecards recorded.*")
        lines.append("")

    return "\n".join(lines)
