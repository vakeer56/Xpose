import {
  LABEL_DISPLAY_NAMES,
  formatTimeShort,
  getVerdictTheme,
  shortId,
} from "../labels";
import type { PublicCampaign } from "../types";

interface CampaignsViewProps {
  campaigns: PublicCampaign[];
  onSelectPost: (postId: string) => void;
}

export function CampaignsView({ campaigns, onSelectPost }: CampaignsViewProps) {
  return (
    <section className="panel full-height-panel" aria-labelledby="campaigns-heading">
      <header className="panel-header">
        <div>
          <h2 id="campaigns-heading" className="panel-title">
            Coordinated Campaign Alerts
          </h2>
          <p className="panel-subtitle">
            Clusters of near-identical media pushed by young accounts or rapid bursts
          </p>
        </div>
        <span className="count-chip">{campaigns.length}</span>
      </header>

      <div className="panel-scroll">
        {campaigns.length === 0 ? (
          <div className="empty-state">
            <p className="empty-title">No coordinated campaigns detected yet</p>
            <p className="empty-hint">
              When multiple young accounts or rapid bursts push matching media across platforms,
              alerts appear here anchored to the earliest post.
            </p>
          </div>
        ) : (
          <div className="campaign-grid">
            {campaigns.map((camp) => (
              <article key={camp.anchor_post_id} className="campaign-card">
                <div className="campaign-card-top">
                  <div className="meta-row">
                    <span className={`severity-pill severity-${camp.severity}`}>
                      {camp.severity.toUpperCase()}
                    </span>
                    <span className="mono-id">Anchor #{shortId(camp.anchor_post_id)}</span>
                  </div>
                  <span className="muted-meta">Updated {formatTimeShort(camp.updated_at)}</span>
                </div>

                <p className="campaign-reason">{camp.coordination_reason || "Coordinated cluster"}</p>

                <div className="campaign-metrics">
                  <div>
                    <span className="meta-label">Posts</span>
                    <span className="meta-val">{camp.post_ids.length}</span>
                  </div>
                  <div>
                    <span className="meta-label">Young Accounts</span>
                    <span className="meta-val">{camp.young_account_count}</span>
                  </div>
                  <div>
                    <span className="meta-label">Median Gap</span>
                    <span className="meta-val">
                      {camp.median_gap_s !== null ? `${camp.median_gap_s.toFixed(2)}s` : "—"}
                    </span>
                  </div>
                  <div>
                    <span className="meta-label">Platforms</span>
                    <span className="meta-val">{camp.platform_types.join(", ")}</span>
                  </div>
                </div>

                <div className="campaign-members">
                  <span className="meta-label">Member Posts &amp; Agent Verdicts</span>
                  <div className="member-chips">
                    {camp.post_ids.map((pid, idx) => {
                      const label = camp.verdict_labels[pid] ?? null;
                      const theme = getVerdictTheme(label);
                      const handle = camp.author_handles[idx] ?? shortId(pid);
                      return (
                        <button
                          key={pid}
                          type="button"
                          className="member-chip-btn"
                          onClick={() => onSelectPost(pid)}
                          title={`Open proof card for ${handle}`}
                        >
                          <span>{handle}</span>
                          <span className={theme.badgeClass}>
                            {label ? LABEL_DISPLAY_NAMES[label] : "Pending"}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
