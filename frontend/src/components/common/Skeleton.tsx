import React from "react";
import { clsx } from "clsx";

export interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: "text" | "circular" | "rectangular";
  width?: string | number;
  height?: string | number;
}

export const Skeleton: React.FC<SkeletonProps> = ({
  variant = "rectangular",
  width,
  height,
  className,
  style,
  ...props
}) => {
  const baseStyles =
    "animate-pulse bg-surface-800/80 border border-border-subtle shrink-0";

  const variantStyles = {
    text: "rounded h-4 w-full my-1",
    circular: "rounded-full",
    rectangular: "rounded-md",
  };

  const computedStyle: React.CSSProperties = {
    ...style,
    width: width !== undefined ? width : undefined,
    height: height !== undefined ? height : undefined,
  };

  return (
    <div
      className={clsx(baseStyles, variantStyles[variant], className)}
      style={computedStyle}
      aria-hidden="true"
      {...props}
    />
  );
};

