# GrillMe — Evaluation & AI Orchestration Architecture (V1 Freeze)

This document defines the frozen V1 architecture across repository understanding, question generation, deterministic evaluation, and diagnostic semantic shadow evaluation.

---

## 1. Implementation Status Summary

| Capability | Status in V1 | Authoritative Control | Fallback Behaviour |
| :--- | :--- | :--- | :--- |
| **Repository Understanding** (`RepositoryUnderstandingAgent`) | **Implemented (Production)** | Gemini 2.5 Flash structured `RepositoryKnowledgeProfile` cached by `content_hash` | Sparse deterministic blueprint (`InterviewBlueprintGenerator.generate_fallback`) |
| **Conversational Question Generation** (`GeminiInterviewEngine`) | **Implemented (Production)** | Phase 7C `InterviewBlueprint` + `AdaptiveProgressionController` + Gemini phrasing (`EVAL`/`AUTO`) | Aligned deterministic template fallback (`build_aligned_fallback_question`) |
| **Deterministic Fact-Checking & Scoring** (`FactCheckingEvaluator` / `EvaluationPipeline`) | **Implemented (Production Default)** | `EVALUATION_MODE=deterministic` governs official scores, coverage, follow-ups, and reports | Always available offline without external LLM dependency |
| **Semantic Shadow Evaluation** (`GeminiSemanticJudge` / `ShadowEvaluationStrategy`) | **Experimental (Diagnostic Only)** | `EVALUATION_MODE=shadow` logs non-interfering `ShadowComparisonRecord` checkpoints only | Deterministic scores, feedback, memory & progression remain untouched |
| **Hybrid Numerical Score Blending** (`EVALUATION_MODE=hybrid`) | **Deferred (Disabled in V1)** | Blocked by `resolve_evaluation_mode()`; logs warning and defaults to `DETERMINISTIC` | Explicit Phase 8E+ empirical authorization required |

---

## 2. Authoritative Request, Retry, and Timeout Budgets

All Gemini calls share explicit wall-clock deadlines and prevent nested retry multiplication:

| Subsystem | Transport Retries | Corrective Retries | Max HTTP Attempts | Wall-Clock Deadline | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Repository Understanding** | `gemini_max_retries=3` | `0` | **4** | `gemini_timeout_seconds=30.0s` | Executes once per indexed repo `content_hash`. |
| **Question Generation** | Dynamic remaining budget (`<= 2`) | `question_generation_max_retries=1` | **3** shared ceiling | `question_generation_timeout_seconds=20.0s` | `wall_deadline_seconds` shared across attempts; eliminates `4 x 2 = 8` multiplication. |
| **Semantic Shadow Judge** | `semantic_evaluation_max_retries=1` | `0` | **2** | `semantic_evaluation_timeout_seconds=15.0s` | Respects caller `max_retries=0`; guarded by `ProviderAvailabilityGuard`. |

### Centralized Transport Retry Policy (`GeminiLLMProvider`)
- **Retryable:** HTTP `429` (transient rate limit only), `500`, `502`, `503`, `504`, `httpx.ConnectError`, `httpx.TimeoutException`, `httpx.RemoteProtocolError`.
- **Fail-Fast (0 retries):** HTTP `400`, `401`, `403`, `404`, and permanent HTTP `429` billing/plan/limit-0 exhaustion (`_is_permanent_quota_exhaustion`).
- **`Retry-After` & Deadline Enforcement:** Parses numeric seconds or HTTP-dates; never sleeps if delay exceeds remaining `wall_deadline_seconds`.

---

## 3. Outage Protection & Failure Diagnostics

- **Provider Outage Guard (`ProviderAvailabilityGuard`):** Thread-safe, per-process guard wired into `get_evaluation_pipeline()` strictly for optional diagnostic shadow evaluation. Trips after `3` consecutive transient `5xx`/`429`/timeout errors for a `60.0s` cooldown (`routing_decision="skipped"`, `routing_reason="skipped:provider_cooldown"`). Automatically half-open probes after cooldown expiry; never suppresses deterministic evaluation or question generation.
- **Sanitized Schema Validation Diagnostics (`ValidationDiagnosticItem`):** Pydantic `ValidationError` and application rejection errors extract `field_path`, `error_category` (`invalid_enum`, `score_out_of_range`, `maximum_length_exceeded`, `missing_field`, etc.), `expected_constraint`, `schema_version`, `truncation_detected` (`finish_reason == "MAX_TOKENS"`), HTTP status, and token metadata. **Raw input values, API keys, system prompts, repo snippets, and candidate text are never persisted in diagnostics.**

---

## 4. Evidence Integrity & Verification Taxonomy

Deterministic fact-checking and semantic validation enforce explicit epistemic distinctions:
- `verified_implementation` (requires non-import executable code evidence backing the specific claim)
- `documented` (supported by `README.md` / Markdown documentation)
- `reasonable_inference` / `candidate_reported` (candidate motivation without inventing code proof)
- `insufficient_evidence` (absence of repository evidence is **never** equated with contradiction)
- `unsupported` (unverified external SLA/scale metrics without supporting benchmarks, blocked from citing code chunks via anti-bleed rules)
- `contradicted` (requires direct refuting evidence at the same component/responsibility scope)

---

## 5. Controlled Phase 8D.3C Benchmark Findings & Reconciliation

During the 42-case ONNX (`all-MiniLM-L6-v2`) live benchmark (`gemini-2.5-flash`, `max_retries=0`, `timeout=15.0s`, `max_output_tokens=1024`):
- **Scope Disclaimer:** The **90.5% (`19/21`)** exact tier agreement was observed **only among the 21 structurally valid responses** (`19/21` valid-only tier agreement, `4/4` contradiction recall, `20/21` follow-up agreement). Across all **42 attempted cases**, deterministic achieved **30/42 (71.4%)**, complete standalone Gemini achieved **19/42 (45.2%)**, and selective simulated hybrid achieved **32/42 (76.2%)** (`38/42 = 90.5%` follow-up agreement). Hybrid scoring therefore remains **disabled for V1**.

### Mutually Exclusive 42-Case Ledger Reconciliation

| Bucket | Count | Outcomes & Case IDs |
| :--- | :--- | :--- |
| **Routed (`27/42`)** | **12 valid** | `H03, H04, H18, H21, H22, H25, H27, H28, H32, H34, H35, H42` |
| | **12 HTTP `503`** | `H10, H11, H12, H13, H14, H15, H19, H29, H31, H38, H39, H41` |
| | **1 timeout (`15s`)** | `H07` |
| | **2 HTTP `200` `schema_validation_error`** | `H26`, `H40` |
| **Unrouted (`15/42`)** | **9 valid** | `H01, H02, H05, H08, H16, H20, H30, H33, H37` |
| | **5 HTTP `503`** | `H06, H09, H17, H24, H36` |
| | **1 HTTP `429`** | `H23` (Batch 1 `1s` spacing; Batch 2 used `7s` spacing with `0` `429`s) |
| **Total** | **42** | **`21` valid + `17` HTTP `503` + `2` schema errors + `1` timeout + `1` HTTP `429`** |

*Token Accounting Reconciliation:* `21` valid responses reported `46,766` tokens (`38,332` prompt, `8,434` completion, `0` thinking, `0` cached); `2` HTTP `200` schema failures (`H26`, `H40`) preserved `4,515` tokens (`3,593` prompt, `922` completion), totaling `51,281` HTTP-200 tokens. All `19` non-200 failures recorded `token_usage_available=False` and nullable `None` counts (explicitly distinguished from `0`).

---

## 6. Known Limitations & Calibration Review (`H03`, `H34`, `H42`, `H24`)

- **`H03` & `H34` (`mid` → `strong` upgrades):** Gemini rewarded accurate low-overlap README/purpose paraphrases (`9.07` and `10.0`) without inventing code grounding, whereas benchmark labels expected `mid` due to missing code mechanisms. Classified as **rubric specificity / benchmark expectation ambiguity**, not threshold tuning.
- **`H42` (hedged wrong module):** Candidate guessed `"I think analytics/aggregator.py maybe handles SQL permissions"`, which Gemini refuted against `analytics/auth.py` and `analytics/aggregator.py` (`contradicted`, `0.0`). Eliminated deterministic false-positive grounding while highlighting sensitivity between **literal factual refutation** and **uncertain hedging labels**.
- **`H24` (`7.0` concise implementation):** Narrowly missed `7.5` `strong` deterministically with `HIGH_CONFIDENCE`, skipping selective routing (`threshold sensitivity`). Preserved without case-specific threshold rules.

---

## 7. Phase 8E.1 Remaining Limitations (Pre-Public Release Review)

The following deterministic scoring and coaching limitations are intentionally documented without changing frozen V1 scoring weights and remain outstanding evaluation improvements to review before public release:

- **Correct-but-unrelated answer (`7.2/10`, `correct=True`):** Under the frozen deterministic evaluator, a factually accurate statement about a different component present in retrieved context still earns factual credit (`tests/test_phase8e1_coaching_accuracy.py::test_seven_case_relevance_diagnostic_matrix`).
- **Wrong-module answer (`6.5/10`, `correct=True`):** Referencing a real symbol from the wrong module receives partial factual credit rather than a strict off-target rejection.
- **Partially relevant (`8.6/10`) vs. fully relevant (`8.4/10`):** Mentioning an explicit caveat (e.g., `"didn't check timeouts"`) alongside a verified claim currently scores slightly higher than a concise fully relevant answer due to frozen deterministic rubric heuristics.
- **Limited deterministic illustrative answer availability:** The Phase 8E.1 strict quality gate refuses to echo candidate answers, generic evaluator praise, planning instructions, or unverified metrics; therefore, non-purpose turns without verified non-instructional blueprint/discrepancy facts intentionally withhold `illustrative_example_answer` and show the structured outline with an honest `Grounding Note`.
- **Future optional Gemini coaching refinement:** A single bounded, non-authoritative post-interview coaching refinement call (strictly prohibited from modifying official scores, claim verdicts, evidence classifications, or checkpoints) remains an optional future enhancement if full conversational sample answers are desired.
