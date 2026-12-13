import {
  LABEL_DISPLAY_NAMES,
  LABEL_PLAIN_MEANINGS,
  formatConfidenceDisplay,
  formatTimeShort,
  getVerdictTheme,
  shortId,
} from "../labels";
import type { PublicVerdict } from "../types";

interface QueuePanelProps {
  queue: PublicVerdict[];
  selectedPostId: string | null;
  onSelectVerdict: (postId: string) => void;
}

export function QueuePanel({ queue, selectedPostId, onSelectVerdict }: QueuePanelProps) {
  return (
    <section className="panel" aria-labelledby="queue-panel-heading">
      <header className="panel-header">
        <div>
          <h2 id="queue-panel-heading" className="panel-title">
            Ranked Reviewer Queue
          </h2>
          <p className="panel-subtitle">
            Non-authentic verdicts first, ordered by priority score
          </p>
        </div>
        <span className="count-chip">{queue.length}</span>
      </header>

      <div className="panel-scroll">
        {queue.length === 0 ? (
          <div className="empty-state">
            <p className="empty-title">No verdicts in the queue yet</p>
            <p className="empty-hint">
              Start the simulator to see flagged and decided posts ranked by priority.
            </p>
          </div>
        ) : (
          <ul className="card-list">
            {queue.map((item) => {
              const theme = getVerdictTheme(item.label);
              const isSelected = item.post_id === selectedPostId;
              const confidenceText = formatConfidenceDisplay(
                item.label,
                item.confidence,
                item.abstained,
              );
              const priorityPct = Math.round(item.priority_score * 100);
              return (
                <li key={item.verdict_id}>
                  <button
                    type="button"
                    className={`queue-item ${isSelected ? "is-selected" : ""}`}
                    onClick={() => onSelectVerdict(item.post_id)}
                  >
                    <div className="queue-item-top">
                      <div className="meta-row">
                        <span className={theme.badgeClass}>
                          {LABEL_DISPLAY_NAMES[item.label]}
                        </span>
                        {item.fragile && (
                          <span
                            className="fragile-pill"
                            title="Verdict flipped under media perturbation self-check"
                          >
                            FRAGILE
                          </span>
                        )}
                      </div>
                      <div className="meta-row">
                        <span
                          className={`review-pill review-${item.human_review_state.toLowerCase()}`}
                          title="Human review state"
                        >
                          {item.human_review_state}
                        </span>
                        <span className="priority-pill" title="Priority score">
                          P {priorityPct}%
                        </span>
                      </div>
                    </div>

                    <p className="label-meaning">{LABEL_PLAIN_MEANINGS[item.label]}</p>

                    <p className="queue-summary">{item.summary}</p>

                    <div className="queue-item-footer">
                      <span className="mono-id">#{shortId(item.post_id)}</span>
                      {item.post && (
                        <span className="muted-meta">
                          {item.post.platform_type} · {item.post.author_handle}
                        </span>
                      )}
                      <span className="confidence-readout">
                        {item.label === "UNCERTAIN" || item.abstained
                          ? confidenceText
                          : `Confidence ${confidenceText}`}
                      </span>
                      <span className="muted-meta">{formatTimeShort(item.decided_at)}</span>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </section>
  );
}
