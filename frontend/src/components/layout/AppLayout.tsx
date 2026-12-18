import React from "react";
import { Navbar } from "./Navbar";

export interface AppLayoutProps {
  children: React.ReactNode;
}

export const AppLayout: React.FC<AppLayoutProps> = ({ children }) => {
  return (
    <div className="min-h-screen flex flex-col bg-background text-surface-200">
      <Navbar />
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {children}
      </main>
      <footer className="border-t border-border-subtle py-6 bg-background-subtle/30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between text-xs text-surface-400 gap-3">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-surface-300">GrillMe</span>
            <span>&bull;</span>
            <span>Evidence-Based AI Technical Interviewer</span>
          </div>
          <div className="flex items-center gap-4 text-surface-400 font-mono text-[11px]">
            <span>FastAPI &bull; LangGraph &bull; ChromaDB</span>
            <span>&bull;</span>
            <span>Phase 6B Foundation</span>
          </div>
        </div>
      </footer>
    </div>
  );
};

