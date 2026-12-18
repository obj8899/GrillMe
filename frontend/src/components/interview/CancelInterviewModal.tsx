import React, { useEffect } from "react";
import { AlertTriangle, X } from "lucide-react";
import { Button } from "@/components/common/Button";

export interface CancelInterviewModalProps {
  isOpen: boolean;
  onClose: () => void;
  onConfirm: () => void;
  isCancelling?: boolean;
}

export const CancelInterviewModal: React.FC<CancelInterviewModalProps> = ({
  isOpen,
  onClose,
  onConfirm,
  isCancelling = false,
}) => {
  // Close on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isOpen && !isCancelling) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, isCancelling, onClose]);

  if (!isOpen) {
    return null;
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm animate-in fade-in duration-200"
      role="dialog"
      aria-modal="true"
      aria-labelledby="cancel-dialog-title"
    >
      <div
        className="w-full max-w-md bg-surface-900 border border-border-default rounded-xl shadow-2xl p-6 relative"
        onClick={(e) => e.stopPropagation()}
      >
        <button
          type="button"
          onClick={onClose}
          disabled={isCancelling}
          className="absolute top-4 right-4 p-1 rounded-lg text-surface-400 hover:text-white hover:bg-surface-800 transition-colors disabled:opacity-50"
          aria-label="Close modal"
        >
          <X className="w-4 h-4" />
        </button>

        <div className="flex items-start gap-4">
          <div className="p-3 rounded-full bg-red-500/10 border border-red-500/25 text-red-400 shrink-0">
            <AlertTriangle className="w-6 h-6" />
          </div>

          <div className="space-y-2">
            <h3 id="cancel-dialog-title" className="text-lg font-semibold text-white">
              End Interview Session?
            </h3>
            <p className="text-xs text-surface-400 leading-relaxed">
              Are you sure you want to end this interview session? This marks the session as cancelled.
              Any completed turns and evaluations will remain saved in the database, but you will not be
              able to submit further answers.
            </p>
          </div>
        </div>

        <div className="mt-6 flex items-center justify-end gap-3 pt-4 border-t border-border-subtle">
          <Button
            variant="ghost"
            size="md"
            onClick={onClose}
            disabled={isCancelling}
          >
            Keep Interviewing
          </Button>

          <Button
            variant="danger"
            size="md"
            onClick={onConfirm}
            isLoading={isCancelling}
          >
            End Interview
          </Button>
        </div>
      </div>
    </div>
  );
};

