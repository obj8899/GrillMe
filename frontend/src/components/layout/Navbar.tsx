import React, { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { CheckCircle2, AlertCircle, RefreshCw, Terminal, History, GitBranch } from "lucide-react";
import { checkBackendHealth } from "@/api/health";
import { ConnectionStatus } from "@/types/api";
import { useSessionStore } from "@/store/sessionStore";
import { Badge } from "@/components/common/Badge";

export const Navbar: React.FC = () => {
  const location = useLocation();
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>("checking");
  const [backendVersion, setBackendVersion] = useState<string | null>(null);
  const activeInterviewId = useSessionStore((state) => state.activeInterviewId);

  const checkConnection = async () => {
    setConnectionStatus("checking");
    try {
      const res = await checkBackendHealth();
      if (res.status === "healthy") {
        setConnectionStatus("connected");
        setBackendVersion(res.version);
      } else {
        setConnectionStatus("disconnected");
      }
    } catch {
      setConnectionStatus("disconnected");
    }
  };

  useEffect(() => {
    checkConnection();
    const interval = setInterval(checkConnection, 30000); // Re-check every 30s
    return () => clearInterval(interval);
  }, []);

  const navLinks = [
    { to: "/", label: "Overview", icon: Terminal },
    { to: "/setup", label: "Setup Repo", icon: GitBranch },
    { to: "/history", label: "History", icon: History },
  ];

  return (
    <header className="sticky top-0 z-40 w-full border-b border-border-default bg-background/85 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center gap-8">
          <Link to="/" className="flex items-center gap-2.5 group">
            <div className="w-8 h-8 rounded-lg bg-surface-900 border border-primary/40 flex items-center justify-center shadow-sm group-hover:border-primary transition-colors">
              <span className="text-primary font-mono font-bold text-base">&gt;_</span>
            </div>
            <div className="flex flex-col">
              <span className="font-bold text-base tracking-tight text-white group-hover:text-primary transition-colors">
                GrillMe
              </span>
              <span className="text-[10px] text-surface-400 -mt-1 font-mono">
                Technical Interviewer
              </span>
            </div>
          </Link>

          <nav className="hidden md:flex items-center gap-1">
            {navLinks.map((link) => {
              const Icon = link.icon;
              const isActive = location.pathname === link.to;
              return (
                <Link
                  key={link.to}
                  to={link.to}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                    isActive
                      ? "bg-surface-800 text-white border border-border-default"
                      : "text-surface-400 hover:text-surface-200 hover:bg-surface-800/40"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{link.label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-3">
          {activeInterviewId && (
            <Link to={`/interview/${activeInterviewId}`} className="hidden sm:inline-flex">
              <Badge variant="primary" size="sm" dot>
                Session in Progress
              </Badge>
            </Link>
          )}

          {/* Backend Connection Indicator */}
          <button
            onClick={checkConnection}
            title="Click to re-verify backend connectivity"
            className="flex items-center gap-2 px-2.5 py-1 rounded-full text-xs font-mono border transition-all hover:bg-surface-800/60"
            style={{
              borderColor:
                connectionStatus === "connected"
                  ? "rgba(16, 185, 129, 0.3)"
                  : connectionStatus === "checking"
                  ? "rgba(245, 158, 11, 0.3)"
                  : "rgba(239, 68, 68, 0.3)",
              backgroundColor:
                connectionStatus === "connected"
                  ? "rgba(16, 185, 129, 0.08)"
                  : connectionStatus === "checking"
                  ? "rgba(245, 158, 11, 0.08)"
                  : "rgba(239, 68, 68, 0.08)",
            }}
          >
            {connectionStatus === "connected" && (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                <span className="text-emerald-300 font-medium text-[11px]">
                  Backend {backendVersion ? `v${backendVersion}` : "Connected"}
                </span>
              </>
            )}
            {connectionStatus === "checking" && (
              <>
                <RefreshCw className="w-3.5 h-3.5 text-amber-400 animate-spin" />
                <span className="text-amber-300 font-medium text-[11px]">Checking...</span>
              </>
            )}
            {connectionStatus === "disconnected" && (
              <>
                <AlertCircle className="w-3.5 h-3.5 text-red-400" />
                <span className="text-red-300 font-medium text-[11px]">Backend Offline</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
};

