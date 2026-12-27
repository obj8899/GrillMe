/**
 * Performance report models matching backend/app/reporting/models.py and evaluation/models.py.
 */

export type PerformanceBand =
  | "exceptional"
  | "proficient"
  | "developing"
  | "needs_work";

export type ClaimVerdict =
  | "supported"
  | "contradicted"
  | "unverified_insufficient_evidence"
  | "general_knowledge"
  | "CORROBORATED"
  | "CONTRADICTED"
  | "UNVERIFIED_INSUFFICIENT_EVIDENCE"
  | "GENERAL_KNOWLEDGE"
  | string;

export type DiscrepancySeverity =
  | "minor"
  | "moderate"
  | "critical"
  | "LOW"
  | "MODERATE"
  | "HIGH"
  | "CRITICAL"
  | string;

export interface EvidenceCitation {
  file_path: string;
  start_line?: number | null;
  end_line?: number | null;
  symbol_name?: string | null;
  snippet?: string | null;
}

export interface DimensionSummary {
  dimension_name: string;
  average_score: number;
  ten_scale_score: number;
  applicable?: boolean;
  assessed_turns?: number;
  top_strengths: string[];
  common_gaps: string[];
  rationale_summary: string | null;
}

export interface TopicPerformance {
  topic_name: string;
  turns_count: number;
  average_score: number;
  status: "proficient" | "needs_improvement";
  strengths: string[];
  weaknesses: string[];
  questions_asked: string[];
}

export interface EvidenceHighlight {
  claim_quote: string;
  verdict: ClaimVerdict;
  file_path: string;
  start_line: number | null;
  end_line: number | null;
  symbol_name: string | null;
  snippet: string | null;
  explanation: string;
}

export interface DiscrepancyExplanation {
  topic: string;
  candidate_assertion: string;
  codebase_reality: string;
  citation: EvidenceCitation;
  severity: DiscrepancySeverity;
  conceptual_explanation: string;
  remediation_advice: string;
  turn_number?: number;
  is_resolved?: boolean;
  resolution_note?: string | null;
}

export interface SuggestedAnswerOutline {
  core_point: string;
  supporting_repository_evidence: string[];
  technical_explanation: string;
  relevant_engineering_tradeoff?: string | null;
  important_limitation?: string | null;
  illustrative_example_answer?: string | null;
  evidence_sufficient_for_example: boolean;
  outline_note?: string | null;
}

export interface ExecutiveAssessment {
  repository_identity: string;
  project_purpose?: string | null;
  interview_type: string;
  difficulty: string;
  primary_questions_count: number;
  follow_up_questions_count: number;
  total_evaluated_answers: number;
  overall_official_score: number;
  demonstrated_strengths: string[];
  top_improvement_opportunity: string;
  coverage_limitations: string[];
  recommended_next_priority: string;
  is_limited_scope: boolean;
}

export interface ConceptFinding {
  concept_name: string;
  stage: string;
  status: string;
  understanding_level: string;
  summary: string;
  supporting_modules: string[];
  evidence_references: string[];
  turn_numbers: number[];
}

export interface ClaimReviewItem {
  claim_id: string;
  turn_number: number;
  topic: string;
  statement: string;
  category: string;
  evidence_basis: string;
  verdict: string;
  explanation: string;
  evidence_references: string[];
  is_retracted_or_resolved: boolean;
  resolution_note?: string | null;
  historical_evidence_basis?: string | null;
  report_assessment_note?: string | null;
}

export interface StageCoverageSummary {
  stage_id: string;
  stage_name: string;
  total_planned_concepts: number;
  explored_concepts: number;
  understood_concepts: number;
  partial_or_clarification_concepts: number;
  untested_concepts: number;
  coverage_status: string;
  explored_concept_names: string[];
  untested_concept_names: string[];
}

export interface InterviewCoverageAnalysis {
  stages: StageCoverageSummary[];
  total_planned_concepts: number;
  explored_concepts_count: number;
  untested_concepts_count: number;
  untested_concepts: string[];
  session_completion_summary: string;
  coverage_note: string;
}

export interface RevisionRoadmapItem {
  priority: number;
  topic_or_concept: string;
  why_it_matters: string;
  target_files_or_modules: string[];
  what_to_review_and_practice: string;
  verification_goal: string;
}

export interface RetryPracticeQuestion {
  question_id: string;
  topic: string;
  target_weakness: string;
  prompt: string;
  difficulty: string;
  hint: string;
  code_reference_file: string | null;
  target_concept?: string;
  reason_for_retry?: string;
  relevant_turn_number?: number;
  expected_learning_objective?: string;
  is_extension_question?: boolean;
}

export interface TurnScorecard {
  turn_index: number;
  topic: string;
  question: string;
  candidate_answer_excerpt: string;
  overall_score: number;
  correctness: boolean;
  is_follow_up: boolean;
  key_strengths: string[];
  key_gaps: string[];
  question_id?: string;
  primary_turn_number?: number;
  follow_up_position?: number;
  full_candidate_answer?: string;
  applicable_dimensions?: string[];
  explained_correctly?: string[];
  missing_reasoning?: string[];
  incorrect_statements?: string[];
  unsupported_claims?: string[];
  relevant_evidence?: string[];
  recommended_improvement?: string;
  suggested_answer_outline?: SuggestedAnswerOutline | null;
  related_concepts_to_revise?: string[];
}

export interface ComprehensiveReport {
  interview_id: string;
  repo_id: string;
  candidate_id: string | null;
  created_at: string;
  completed_at: string;
  total_turns: number;

  overall_score: number;
  performance_band: PerformanceBand;
  executive_summary: string;
  key_strengths: string[];
  critical_growth_areas: string[];

  dimensional_breakdown: DimensionSummary[];
  topic_breakdowns: TopicPerformance[];
  weak_topics: string[];
  strong_topics: string[];

  evidence_highlights: EvidenceHighlight[];
  discrepancy_explanations: DiscrepancyExplanation[];

  retry_questions: RetryPracticeQuestion[];
  actionable_recommendations: string[];

  turn_scorecards: TurnScorecard[];

  // Phase 8E additive coaching fields
  report_version?: string;
  interview_type?: string;
  difficulty?: string;
  primary_questions_count?: number;
  follow_up_questions_count?: number;
  repository_version?: Record<string, unknown>;
  executive_assessment?: ExecutiveAssessment | null;
  concept_strengths?: ConceptFinding[];
  concept_gaps?: ConceptFinding[];
  claim_reviews?: ClaimReviewItem[];
  coverage_analysis?: InterviewCoverageAnalysis | null;
  revision_roadmap?: RevisionRoadmapItem[];

  // Legacy compatibility keys
  average_score?: number;
  summary?: string;
  recommendations?: string[];
}
