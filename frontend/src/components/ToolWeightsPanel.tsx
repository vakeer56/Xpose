import { formatTimeShort } from "../labels";
import type { ToolWeightsSnapshotResponse } from "../types";

interface ToolWeightsPanelProps {
  toolWeights: ToolWeightsSnapshotResponse;
}

const TOOL_ORDER = ["metadata", "provenance", "classifier", "claim_check"];

export function ToolWeightsPanel({ toolWeights }: ToolWeightsPanelProps) {
  const latest = toolWeights.history[0];
  const previous = toolWeights.history[1] ?? null;

  return (
    <section className="panel full-height-panel" aria-labelledby="weights-heading">
      <header className="panel-header">
        <div>
          <h2 id="weights-heading" className="panel-title">
            Tool Weights &amp; Version History
          </h2>
          <p className="panel-subtitle">
            Append-only forensic fusion weights updated strictly from reviewer overrides
          </p>
        </div>
        <span className="count-chip">Active v{toolWeights.active_version}</span>
      </header>

      <div className="panel-scroll">
        <div className="weights-summary-card">
          <div className="weights-summary-head">
            <h3>
              Current Snapshot: <strong>Weights v{toolWeights.active_version}</strong>
            </h3>
            {previous && (
              <span className="muted-meta">
                Comparing v{previous.version} → v{latest?.version ?? toolWeights.active_version}
              </span>
            )}
          </div>

          <table className="variant-table">
            <thead>
              <tr>
                <th>Forensic Tool</th>
                {previous && <th>Before (v{previous.version})</th>}
                <th>Current (v{toolWeights.active_version})</th>
                {previous && <th>Change</th>}
              </tr>
            </thead>
            <tbody>
              {TOOL_ORDER.map((tool) => {
                const cur = toolWeights.weights[tool] ?? 1.0;
                const prev = previous ? (previous.weights[tool] ?? 1.0) : cur;
                const delta = cur - prev;
                return (
                  <tr key={tool}>
                    <td>
                      <code>{tool}</code>
                    </td>
                    {previous && <td>{prev.toFixed(2)}</td>}
                    <td>
                      <strong>{cur.toFixed(2)}</strong>
                    </td>
                    {previous && (
                      <td>
                        <span
                          className={
                            delta > 1e-4
                              ? "delta-pos"
                              : delta < -1e-4
                                ? "delta-neg"
                                : "muted-meta"
                          }
                        >
                          {delta >= 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2)}
                        </span>
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <h3 className="section-heading" style={{ marginTop: "18px" }}>
          Version Snapshots ({toolWeights.history.length})
        </h3>
        <div className="campaign-grid">
          {toolWeights.history.map((snap) => (
            <article key={snap.version} className="campaign-card">
              <div className="campaign-card-top">
                <span className="tool-tag">Weights v{snap.version}</span>
                <span className="muted-meta">
                  {snap.created_at ? formatTimeShort(snap.created_at) : "Startup default"}
                </span>
              </div>
              <p className="muted-meta">{snap.reason || "—"}</p>
              <div className="post-meta-grid">
                {TOOL_ORDER.map((tool) => (
                  <div key={tool}>
                    <span className="meta-label">{tool}</span>
                    <span className="meta-val">{(snap.weights[tool] ?? 1.0).toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
