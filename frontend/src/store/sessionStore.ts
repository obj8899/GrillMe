import { create } from "zustand";
import { persist } from "zustand/middleware";
import { InterviewStatus } from "@/types/interview";
import { PerformanceBand } from "@/types/report";

export interface SavedSessionItem {
  interview_id: string;
  repo_id: string;
  candidate_id?: string | null;
  created_at: string;
  status: InterviewStatus;
  overall_score?: number | null;
  performance_band?: PerformanceBand | null;
  interview_type?: string;
  difficulty?: string;
  total_turns?: number;
}

export interface ReadyRepository {
  repo_id: string;
  repo_url: string;
  full_name: string;
  default_branch?: string;
  stars?: number;
  description?: string | null;
  total_chunks?: number;
  languages?: string[];
}

interface SessionState {
  activeInterviewId: string | null;
  recentSessions: SavedSessionItem[];
  activeRepository: ReadyRepository | null;
  setActiveInterviewId: (id: string | null) => void;
  setActiveRepository: (repo: ReadyRepository | null) => void;
  upsertSession: (session: SavedSessionItem) => void;
  removeSession: (interviewId: string) => void;
  clearAllSessions: () => void;
}

export const useSessionStore = create<SessionState>()(
  persist(
    (set) => ({
      activeInterviewId: null,
      recentSessions: [],
      activeRepository: null,

      setActiveInterviewId: (id) => set({ activeInterviewId: id }),
      setActiveRepository: (repo) => set({ activeRepository: repo }),

      upsertSession: (session) =>
        set((state) => {
          const filtered = state.recentSessions.filter(
            (s) => s.interview_id !== session.interview_id
          );
          return {
            recentSessions: [session, ...filtered].slice(0, 50),
          };
        }),

      removeSession: (interviewId) =>
        set((state) => ({
          recentSessions: state.recentSessions.filter(
            (s) => s.interview_id !== interviewId
          ),
          activeInterviewId:
            state.activeInterviewId === interviewId
              ? null
              : state.activeInterviewId,
        })),

      clearAllSessions: () => set({ recentSessions: [], activeInterviewId: null }),
    }),
    {
      name: "grillme_sessions_cache",
    }
  )
);

