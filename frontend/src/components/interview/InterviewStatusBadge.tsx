import React from "react";
import { InterviewStatus } from "@/types/interview";
import { Badge } from "@/components/common/Badge";

export interface InterviewStatusBadgeProps {
  status: InterviewStatus;
  size?: "sm" | "md";
}

export const InterviewStatusBadge: React.FC<InterviewStatusBadgeProps> = ({
  status,
  size = "sm",
}) => {
  switch (status) {
    case "waiting_for_answer":
      return (
        <Badge variant="warning" size={size} dot>
          Awaiting Answer
        </Badge>
      );
    case "completed":
      return (
        <Badge variant="success" size={size} dot>
          Completed
        </Badge>
      );
    case "cancelled":
      return (
        <Badge variant="danger" size={size}>
          Cancelled
        </Badge>
      );
    case "in_progress":
      return (
        <Badge variant="primary" size={size} dot>
          In Progress
        </Badge>
      );
    case "created":
    default:
      return (
        <Badge variant="default" size={size}>
          Initialized
        </Badge>
      );
  }
};
