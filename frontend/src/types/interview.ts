/**
 * Interview domain models matching backend/app/interview/models.py and state.py.
 */

export type InterviewStatus =
  | "created"
  | "in_progress"
  | "waiting_for_answer"
  | "completed"
  | "cancelled";

export interface CreateInterviewRequest {
  repo_id?: string | null;
  repo_url?: string | null;
  interview_type?: string;
  difficulty?: "junior" | "medium" | "senior" | string;
  max_turns?: number;
  planned_questions?: number;
  max_follow_ups?: number;
  candidate_id?: string | null;
  initial_topic?: string | null;
}

export interface AnswerRequest {
  answer: string;
}

export interface EvidenceCitation {
  file_path: string;
  start_line?: number | null;
  end_line?: number | null;
  symbol_name?: string | null;
  snippet?: string | null;
}

export interface DimensionScore {
  score: number;
  rationale?: string;
  strengths?: string[];
  gaps?: string[];
}

export interface TurnEvaluation {
  overall_score?: number;
  overall_turn_score?: number;
  feedback?: string;
  strengths?: string[];
  weaknesses?: string[];
  gaps?: string[];
  citations?: EvidenceCitation[];
  technical_accuracy?: DimensionScore | number;
  grounding_score?: number;
  depth_score?: number;
  implementation_depth?: DimensionScore | number;
  architectural_clarity?: DimensionScore | number;
  edge_case_awareness?: DimensionScore | number;
  [key: string]: unknown;
}

export interface TurnResponse {
  turn_index: number;
  topic: string;
  question: string;
  candidate_answer: string | null;
  score: number | null;
  feedback: string | null;
  evaluation: TurnEvaluation | null;
  is_follow_up: boolean;
}

export interface InterviewResponse {
  interview_id: string;
  repo_id: string;
  status: InterviewStatus;
  current_turn: number;
  max_turns: number;
  total_turns: number;
  current_topic: string | null;
  current_question: string | null;
  turns: TurnResponse[];
  latest_evaluation: Record<string, unknown> | null;
  final_report: Record<string, unknown> | null;
  overall_score: number | null;
  created_at: string;
  updated_at: string;
}

