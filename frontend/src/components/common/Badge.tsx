import React from "react";
import { clsx } from "clsx";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?:
    | "default"
    | "primary"
    | "success"
    | "warning"
    | "danger"
    | "outline";
  size?: "sm" | "md";
  dot?: boolean;
}

export const Badge: React.FC<BadgeProps> = ({
  children,
  className,
  variant = "default",
  size = "md",
  dot = false,
  ...props
}) => {
  const baseStyles =
    "inline-flex items-center font-medium rounded-full border transition-colors select-none";

  const variantStyles = {
    default:
      "bg-surface-800 text-surface-300 border-border-subtle",
    primary:
      "bg-primary/10 text-accent border-primary/25",
    success:
      "bg-emerald-500/10 text-emerald-400 border-emerald-500/25",
    warning:
      "bg-amber-500/10 text-amber-300 border-amber-500/25",
    danger:
      "bg-red-500/10 text-red-400 border-red-500/25",
    outline:
      "bg-transparent text-surface-400 border-border-default",
  };

  const dotStyles = {
    default: "bg-surface-400",
    primary: "bg-primary",
    success: "bg-emerald-400",
    warning: "bg-amber-400",
    danger: "bg-red-400",
    outline: "bg-surface-500",
  };

  const sizeStyles = {
    sm: "text-[11px] px-2 py-0.5 gap-1",
    md: "text-xs px-2.5 py-1 gap-1.5",
  };

  return (
    <span
      className={clsx(
        baseStyles,
        variantStyles[variant],
        sizeStyles[size],
        className
      )}
      {...props}
    >
      {dot && (
        <span
          className={clsx("w-1.5 h-1.5 rounded-full shrink-0", dotStyles[variant])}
          aria-hidden="true"
        />
      )}
      <span>{children}</span>
    </span>
  );
};

