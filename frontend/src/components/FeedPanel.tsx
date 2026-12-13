import {
  LABEL_DISPLAY_NAMES,
  formatTimeShort,
  getStatusBadgeClass,
  getVerdictTheme,
  shortId,
} from "../labels";
import type { PublicPost } from "../types";

interface FeedPanelProps {
  posts: PublicPost[];
  selectedPostId: string | null;
  onSelectPost: (postId: string) => void;
}

export function FeedPanel({ posts, selectedPostId, onSelectPost }: FeedPanelProps) {
  return (
    <section className="panel" aria-labelledby="feed-panel-heading">
      <header className="panel-header">
        <div>
          <h2 id="feed-panel-heading" className="panel-title">
            Incoming Feed
          </h2>
          <p className="panel-subtitle">Simulated multi-platform stream</p>
        </div>
        <span className="count-chip">{posts.length}</span>
      </header>

      <div className="panel-scroll">
        {posts.length === 0 ? (
          <div className="empty-state">
            <p className="empty-title">Start the simulator to see the feed</p>
            <p className="empty-hint">
              Run <code>cd backend &amp;&amp; uv run python -m simulator.run</code> in another
              terminal to stream posts into Xpose.
            </p>
          </div>
        ) : (
          <ul className="card-list">
            {posts.map((post) => {
              const isSelected = post.post_id === selectedPostId;
              const verdict = post.verdict_summary;
              const verdictTheme = getVerdictTheme(verdict?.label);
              return (
                <li key={post.post_id}>
                  <button
                    type="button"
                    className={`feed-item ${isSelected ? "is-selected" : ""}`}
                    onClick={() => onSelectPost(post.post_id)}
                  >
                    <div className="feed-item-top">
                      <div className="meta-row">
                        <span className={`platform-pill platform-${post.platform_type}`}>
                          {post.platform_type}
                        </span>
                        <span className="author-handle">{post.author_handle}</span>
                        <span className="muted-meta">
                          {post.account_age_days}d · {post.author_followers.toLocaleString()} flw
                        </span>
                      </div>
                      <span className={getStatusBadgeClass(post.pipeline_status)}>
                        {post.pipeline_status}
                      </span>
                    </div>

                    <div className="feed-item-body">
                      {post.has_media && post.media_url && post.media_type === "image" && (
                        <img
                          src={post.media_url}
                          alt={`Media preview for ${post.author_handle}`}
                          className="feed-thumb"
                          loading="lazy"
                        />
                      )}
                      {post.media_type === "video" && (
                        <div className="feed-thumb video-thumb-placeholder" aria-hidden="true">
                          VIDEO
                        </div>
                      )}
                      <div className="feed-text-col">
                        <p className="caption-preview">
                          {post.caption || <span className="muted-italic">No caption text</span>}
                        </p>
                        <div className="feed-item-footer">
                          <span className="mono-id">#{shortId(post.post_id)}</span>
                          <span className="muted-meta">{formatTimeShort(post.ingested_at)}</span>
                          {post.triage_score !== null && (
                            <span className="muted-meta">
                              triage {Math.round(post.triage_score * 100)}%
                            </span>
                          )}
                          {verdict && (
                            <span className={verdictTheme.badgeClass}>
                              {LABEL_DISPLAY_NAMES[verdict.label]}
                            </span>
                          )}
                        </div>
                      </div>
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
