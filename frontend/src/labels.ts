import type { CampaignSeverity, PipelineStatus, PublicVerdict, VerdictLabel } from "./types";

export const LABEL_DISPLAY_NAMES: Record<VerdictLabel, string> = {
  AI_GENERATED: "AI Generated",
  MANIPULATED: "Manipulated",
  MISLEADING_CONTEXT: "Misleading Context",
  UNCERTAIN: "Uncertain",
  AUTHENTIC: "Authentic",
};

/**
 * Plain-language one-line meaning shown on both reviewer queue rows and proof cards.
 */
export const LABEL_PLAIN_MEANINGS: Record<VerdictLabel, string> = {
  AI_GENERATED: "Created by an AI tool",
  MANIPULATED: "Real media that was edited or altered",
  MISLEADING_CONTEXT: "Genuine media shared with a false claim",
  AUTHENTIC: "Consistent with genuine, unaltered content",
  UNCERTAIN: "The agent chose not to guess",
};

export interface VerdictColorTokens {
  badgeClass: string;
  nodeFill: string;
  nodeStroke: string;
  nodeText: string;
}

/**
 * Colors are derived strictly from the agent's own verdict label (or unjudged null state).
 */
export function getVerdictTheme(label: VerdictLabel | null | undefined): VerdictColorTokens {
  switch (label) {
    case "AI_GENERATED":
      return {
        badgeClass: "badge-verdict badge-ai",
        nodeFill: "#451220",
        nodeStroke: "#f43f5e",
        nodeText: "#ffe4e6",
      };
    case "MANIPULATED":
      return {
        badgeClass: "badge-verdict badge-manipulated",
        nodeFill: "#432009",
        nodeStroke: "#f97316",
        nodeText: "#ffedd5",
      };
    case "MISLEADING_CONTEXT":
      return {
        badgeClass: "badge-verdict badge-misleading",
        nodeFill: "#31164a",
        nodeStroke: "#c084fc",
        nodeText: "#f3e8ff",
      };
    case "UNCERTAIN":
      return {
        badgeClass: "badge-verdict badge-uncertain",
        nodeFill: "#2f2a14",
        nodeStroke: "#eab308",
        nodeText: "#fef9c3",
      };
    case "AUTHENTIC":
      return {
        badgeClass: "badge-verdict badge-authentic",
        nodeFill: "#0b3629",
        nodeStroke: "#10b981",
        nodeText: "#d1fae5",
      };
    default:
      return {
        badgeClass: "badge-verdict badge-unjudged",
        nodeFill: "#1e293b",
        nodeStroke: "#64748b",
        nodeText: "#e2e8f0",
      };
  }
}

export function formatConfidenceDisplay(
  label: VerdictLabel,
  confidence: number,
  abstained: boolean,
): string {
  if (label === "UNCERTAIN" || abstained) {
    return "The agent chose not to guess";
  }
  return `${Math.round(confidence * 100)}%`;
}

export function isNonAuthenticLabel(label: VerdictLabel): boolean {
  return (
    label === "AI_GENERATED" ||
    label === "MANIPULATED" ||
    label === "MISLEADING_CONTEXT"
  );
}

function queueTier(label: VerdictLabel): number {
  if (isNonAuthenticLabel(label)) return 0;
  if (label === "UNCERTAIN") return 1;
  return 2;
}

export function compareQueueItems(a: PublicVerdict, b: PublicVerdict): number {
  const tierDiff = queueTier(a.label) - queueTier(b.label);
  if (tierDiff !== 0) return tierDiff;
  const prioDiff = b.priority_score - a.priority_score;
  if (Math.abs(prioDiff) > 1e-9) return prioDiff;
  return Date.parse(b.decided_at) - Date.parse(a.decided_at);
}

export function getStatusBadgeClass(status: PipelineStatus): string {
  switch (status) {
    case "NEW":
      return "status-pill status-new";
    case "TRIAGED_SAFE":
      return "status-pill status-safe";
    case "INVESTIGATING":
      return "status-pill status-investigating";
    case "COMPLETED":
      return "status-pill status-completed";
  }
}

export function getSeverityRank(severity: CampaignSeverity): number {
  switch (severity) {
    case "high":
      return 0;
    case "medium":
      return 1;
    case "low":
      return 2;
  }
}

export function shortId(id: string): string {
  return id.length > 8 ? id.slice(0, 8) : id;
}

export function formatTimeShort(iso: string): string {
  const ms = Date.parse(iso);
  if (Number.isNaN(ms)) return iso;
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}
