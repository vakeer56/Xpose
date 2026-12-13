import { formatTimeShort, shortId } from "../labels";
import type { PublicAgentLog } from "../types";

interface AgentLogPanelProps {
  logs: PublicAgentLog[];
  filterPostId: string | null;
  onClearFilter: () => void;
  onSelectPost: (postId: string) => void;
}

function summarizeLogOutcome(logRow: PublicAgentLog): { text: string; kind: string } {
  const out = logRow.tool_output;
  if (out.skipped === true) {
    const dropped = out.dropped_by_cap === true;
    return {
      text: dropped ? "SKIPPED (CAP)" : "SKIPPED",
      kind: dropped ? "log-chip-warn" : "log-chip-muted",
    };
  }
  if (typeof out.label === "string") {
    return { text: out.label, kind: "log-chip-accent" };
  }
  if (typeof out.score === "number") {
    const pct = `${Math.round(out.score * 100)}%`;
    return {
      text: `score ${pct}`,
      kind: out.score >= 0.65 ? "log-chip-high" : out.score <= 0.3 ? "log-chip-low" : "log-chip-muted",
    };
  }
  if (typeof out.fragile === "boolean") {
    return {
      text: out.fragile ? "FRAGILE" : "ROBUST",
      kind: out.fragile ? "log-chip-warn" : "log-chip-low",
    };
  }
  return { text: "DONE", kind: "log-chip-muted" };
}

export function AgentLogPanel({
  logs,
  filterPostId,
  onClearFilter,
  onSelectPost,
}: AgentLogPanelProps) {
  const visibleLogs = filterPostId
    ? logs.filter((l) => l.post_id === filterPostId)
    : logs;

  return (
    <section className="panel" aria-labelledby="log-panel-heading">
      <header className="panel-header">
        <div>
          <h2 id="log-panel-heading" className="panel-title">
            Live Agent Log
          </h2>
          <p className="panel-subtitle">Triage, tool execution, and verdict audit steps</p>
        </div>
        <div className="meta-row">
          {filterPostId && (
            <button
              type="button"
              className="filter-clear-btn"
              onClick={onClearFilter}
              title="Show logs for all posts"
            >
              Post #{shortId(filterPostId)} ✕
            </button>
          )}
          <span className="count-chip">{visibleLogs.length}</span>
        </div>
      </header>

      <div className="panel-scroll">
        {visibleLogs.length === 0 ? (
          <div className="empty-state">
            <p className="empty-title">No agent steps recorded yet</p>
            <p className="empty-hint">
              Start the simulator to see live triage, forensic tool selection, and verdict steps.
            </p>
          </div>
        ) : (
          <ul className="log-list">
            {visibleLogs.map((entry) => {
              const outcome = summarizeLogOutcome(entry);
              const finding =
                typeof entry.tool_output.finding === "string" ? entry.tool_output.finding : null;
              return (
                <li key={`${entry.post_id}:${entry.step_sequence}`} className="log-item">
                  <div className="log-item-top">
                    <div className="meta-row">
                      <button
                        type="button"
                        className="mono-link"
                        onClick={() => onSelectPost(entry.post_id)}
                      >
                        #{shortId(entry.post_id)}
                      </button>
                      <span className="step-seq">step {entry.step_sequence}</span>
                      <span className="tool-tag">{entry.tool_name}</span>
                    </div>
                    <div className="meta-row">
                      <span className={`log-chip ${outcome.kind}`}>{outcome.text}</span>
                      <span className="muted-meta">{formatTimeShort(entry.executed_at)}</span>
                    </div>
                  </div>
                  {entry.agent_reasoning && (
                    <p className="log-reasoning">{entry.agent_reasoning}</p>
                  )}
                  {finding && finding !== entry.agent_reasoning && (
                    <p className="log-finding">{finding}</p>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </section>
  );
}
