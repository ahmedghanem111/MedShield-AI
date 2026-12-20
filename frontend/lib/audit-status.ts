import type { AuditStatus } from "@/types";

export const terminalStatuses = new Set<AuditStatus>(["validated", "completed", "failed"]);

export const statusLabels: Record<AuditStatus, string> = {
  queued: "Queued",
  processing: "Processing",
  validated: "Validated",
  completed: "Completed",
  failed: "Failed",
};

export const statusStyles: Record<AuditStatus, string> = {
  queued: "border-amber-300/15 bg-amber-300/10 text-amber-200",
  processing: "border-blue-300/15 bg-blue-300/10 text-blue-200",
  validated: "border-emerald-300/15 bg-emerald-300/10 text-emerald-200",
  completed: "border-emerald-300/15 bg-emerald-300/10 text-emerald-200",
  failed: "border-red-300/15 bg-red-300/10 text-red-200",
};

export function isFinished(status: AuditStatus) {
  return status === "completed" || status === "validated";
}
