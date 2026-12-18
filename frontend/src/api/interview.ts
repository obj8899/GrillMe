import { apiClient } from "./client";
import {
  AnswerRequest,
  CreateInterviewRequest,
  InterviewResponse,
} from "@/types/interview";

/**
 * Initialize a new interview session and fetch the initial question.
 */
export async function createInterview(
  request: CreateInterviewRequest
): Promise<InterviewResponse> {
  const response = await apiClient.post<InterviewResponse>("/api/interviews", request);
  return response.data;
}

/**
 * Retrieve current interview state, conversation turns, and active question.
 */
export async function getInterview(
  interviewId: string
): Promise<InterviewResponse> {
  const response = await apiClient.get<InterviewResponse>(
    `/api/interviews/${encodeURIComponent(interviewId)}`
  );
  return response.data;
}

/**
 * Submit candidate answer to current question and advance graph.
 */
export async function submitAnswer(
  interviewId: string,
  answer: string
): Promise<InterviewResponse> {
  const payload: AnswerRequest = { answer };
  const response = await apiClient.post<InterviewResponse>(
    `/api/interviews/${encodeURIComponent(interviewId)}/answer`,
    payload
  );
  return response.data;
}

/**
 * Recover/resume an active session for a reconnecting candidate.
 */
export async function resumeInterview(
  interviewId: string
): Promise<InterviewResponse> {
  const response = await apiClient.post<InterviewResponse>(
    `/api/interviews/${encodeURIComponent(interviewId)}/resume`
  );
  return response.data;
}

/**
 * Cancel an ongoing interview session.
 */
export async function cancelInterview(
  interviewId: string
): Promise<InterviewResponse> {
  const response = await apiClient.post<InterviewResponse>(
    `/api/interviews/${encodeURIComponent(interviewId)}/cancel`
  );
  return response.data;
}

