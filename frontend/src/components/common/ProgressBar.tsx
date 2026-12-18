import React from "react";
import { clsx } from "clsx";

export interface ProgressBarProps extends React.HTMLAttributes<HTMLDivElement> {
  value?: number; // 0 to 100
  max?: number;
  label?: string;
  showValue?: boolean;
  indeterminate?: boolean;
  variant?: "primary" | "success" | "warning" | "danger";
  size?: "sm" | "md" | "lg";
}

export const ProgressBar: React.FC<ProgressBarProps> = ({
  value = 0,
  max = 100,
  label,
  showValue = false,
  indeterminate = false,
  variant = "primary",
  size = "md",
  className,
  ...props
}) => {
  const percentage = Math.min(100, Math.max(0, (value / max) * 100));

  const variantBarStyles = {
    primary: "bg-primary",
    success: "bg-emerald-500",
    warning: "bg-amber-500",
    danger: "bg-red-500",
  };

  const sizeStyles = {
    sm: "h-1.5",
    md: "h-2.5",
    lg: "h-3.5",
  };

  return (
    <div className={clsx("w-full", className)} {...props}>
      {(label || (showValue && !indeterminate)) && (
        <div className="flex justify-between items-center text-xs mb-1.5 font-medium">
          {label && <span className="text-surface-300">{label}</span>}
          {showValue && !indeterminate && (
            <span className="text-surface-400 font-mono">
              {Math.round(percentage)}%
            </span>
          )}
        </div>
      )}
      <div
        className={clsx(
          "w-full bg-surface-900 border border-border-subtle rounded-full overflow-hidden",
          sizeStyles[size]
        )}
        role="progressbar"
        aria-valuenow={indeterminate ? undefined : value}
        aria-valuemin={0}
        aria-valuemax={max}
        aria-busy={indeterminate ? true : undefined}
      >
        <div
          className={clsx(
            "h-full rounded-full transition-all duration-300 ease-out",
            indeterminate
              ? "w-full animate-pulse bg-gradient-to-r from-primary/30 via-primary to-primary/30"
              : variantBarStyles[variant]
          )}
          style={indeterminate ? undefined : { width: `${percentage}%` }}
        />
      </div>
    </div>
  );
};

