import { useEffect, useMemo, useRef, useState } from "react";
import {
  LABEL_DISPLAY_NAMES,
  LABEL_PLAIN_MEANINGS,
  formatConfidenceDisplay,
  formatTimeShort,
  getVerdictTheme,
  shortId,
} from "../labels";
import type {
  PublicAgentLog,
  PublicPost,
  PublicVerdict,
  ReviewResponse,
  VerdictLabel,
} from "../types";
import type { ReviewSubmitInput } from "../useLiveDashboard";

const ALL_VERDICT_LABELS: VerdictLabel[] = [
  "AUTHENTIC",
  "MANIPULATED",
  "AI_GENERATED",
  "MISLEADING_CONTEXT",
  "UNCERTAIN",
];

interface ProofCardProps {
  verdict: PublicVerdict | null;
  post: PublicPost | null;
  logs: PublicAgentLog[];
  isOpen: boolean;
  onClose: () => void;
  onSubmitReview: (input: ReviewSubmitInput) => Promise<ReviewResponse>;
}

export function ProofCard({
  verdict,
  post,
  logs,
  isOpen,
  onClose,
  onSubmitReview,
}: ProofCardProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const [note, setNote] = useState("");
  const [overrideLabel, setOverrideLabel] = useState<VerdictLabel>("AUTHENTIC");
  const [submitting, setSubmitting] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [lastOutcome, setLastOutcome] = useState<ReviewResponse | null>(null);

  const overrideOptions = useMemo(() => {
    if (!verdict) return ALL_VERDICT_LABELS;
    return ALL_VERDICT_LABELS.filter((lbl) => lbl !== verdict.label);
  }, [verdict]);

  useEffect(() => {
    if (overrideOptions.length > 0 && !overrideOptions.includes(overrideLabel)) {
      setOverrideLabel(overrideOptions[0]);
    }
  }, [overrideOptions, overrideLabel]);

  useEffect(() => {
    setNote("");
    setReviewError(null);
    setLastOutcome(null);
    setSubmitting(false);
  }, [verdict?.verdict_id]);

  useEffect(() => {
    if (!isOpen) return;
    closeBtnRef.current?.focus();
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen || (!verdict && !post)) {
    return null;
  }

  const activePost = verdict?.post ?? post;
  const postId = verdict?.post_id ?? activePost?.post_id ?? "";
  const postLogs = logs
    .filter((l) => l.post_id === postId)
    .sort((a, b) => a.step_sequence - b.step_sequence);

  const theme = getVerdictTheme(verdict?.label);
  const confidenceText = verdict
    ? formatConfidenceDisplay(verdict.label, verdict.confidence, verdict.abstained)
    : "Pending";

  const handleConfirm = async () => {
    if (!verdict || submitting) return;
    setSubmitting(true);
    setReviewError(null);
    try {
      const res = await onSubmitReview({
        verdictId: verdict.verdict_id,
        action: "confirm",
        note,
      });
      setLastOutcome(res);
    } catch (err) {
      setReviewError((err as Error).message || "Failed to confirm verdict");
    } finally {
      setSubmitting(false);
    }
  };

  const handleOverride = async () => {
    if (!verdict || submitting) return;
    setSubmitting(true);
    setReviewError(null);
    try {
      const res = await onSubmitReview({
        verdictId: verdict.verdict_id,
        action: "override",
        newLabel: overrideLabel,
        note,
      });
      setLastOutcome(res);
    } catch (err) {
      setReviewError((err as Error).message || "Failed to override verdict");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="proof-drawer"
        aria-labelledby="proof-card-title"
        aria-modal="true"
        role="dialog"
        onClick={(ev) => ev.stopPropagation()}
      >
        <header className="proof-header">
          <div>
            <p className="proof-kicker">Proof Card · #{shortId(postId)}</p>
            <h2 id="proof-card-title" className="proof-title">
              {verdict ? LABEL_DISPLAY_NAMES[verdict.label] : "Investigation In Progress"}
            </h2>
            {verdict && (
              <p className="proof-meaning">{LABEL_PLAIN_MEANINGS[verdict.label]}</p>
            )}
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="close-btn"
            onClick={onClose}
            aria-label="Close proof card"
          >
            ✕
          </button>
        </header>

        <div className="proof-body">
          {activePost && (
            <section className="proof-section">
              <div className="post-meta-grid">
                <div>
                  <span className="meta-label">Platform</span>
                  <span className="meta-val">{activePost.platform_type}</span>
                </div>
                <div>
                  <span className="meta-label">Author</span>
                  <span className="meta-val">{activePost.author_handle}</span>
                </div>
                <div>
                  <span className="meta-label">Account Age</span>
                  <span className="meta-val">{activePost.account_age_days} days</span>
                </div>
                <div>
                  <span className="meta-label">Followers</span>
                  <span className="meta-val">{activePost.author_followers.toLocaleString()}</span>
                </div>
              </div>

              {activePost.has_media && activePost.media_url && activePost.media_type === "image" && (
                <div className="proof-media-wrap">
                  <img
                    src={activePost.media_url}
                    alt={`Evidence media for ${activePost.author_handle}`}
                    className="proof-media-img"
                  />
                </div>
              )}
              {activePost.has_media && activePost.media_url && activePost.media_type === "video" && (
                <div className="proof-media-wrap">
                  <video
                    src={activePost.media_url}
                    controls
                    preload="metadata"
                    className="proof-media-img"
                  />
                </div>
              )}

              {activePost.caption && (
                <blockquote className="proof-caption">{activePost.caption}</blockquote>
              )}
            </section>
          )}

          {verdict ? (
            <>
              <section className="proof-section">
                <div className="verdict-metrics-row">
                  <div className="metric-box">
                    <span className="meta-label">Verdict</span>
                    <span className={theme.badgeClass}>{LABEL_DISPLAY_NAMES[verdict.label]}</span>
                  </div>
                  <div className="metric-box">
                    <span className="meta-label">Confidence</span>
                    <span className="metric-value-lg">{confidenceText}</span>
                  </div>
                  <div className="metric-box">
                    <span className="meta-label">Priority Score</span>
                    <span className="metric-value-lg">
                      {Math.round(verdict.priority_score * 100)}%
                    </span>
                  </div>
                  <div className="metric-box">
                    <span className="meta-label">Review State</span>
                    <span
                      className={`review-pill review-${verdict.human_review_state.toLowerCase()}`}
                    >
                      {verdict.human_review_state}
                    </span>
                  </div>
                </div>

                {verdict.fragile && (
                  <div className="fragile-alert" role="status">
                    <strong>FRAGILE VERDICT:</strong> Perturbation self-check flipped the label
                    under{" "}
                    {verdict.self_check.flipped_variants.join(", ") || "media transforms"}.
                    Confidence reduced by{" "}
                    {Math.round(verdict.self_check.confidence_penalty * 100)}%.
                  </div>
                )}

                <h3 className="section-heading">Summary</h3>
                <p className="proof-summary">{verdict.summary}</p>

                <h3 className="section-heading">What Would Change This Verdict</h3>
                <p className="counterfactual-box">
                  {verdict.counterfactual || "No counterfactual recorded."}
                </p>
              </section>

              <section className="proof-section review-action-section" aria-label="Reviewer decision">
                <h3 className="section-heading">Reviewer Decision</h3>
                {verdict.human_review_state === "PENDING" ? (
                  <div className="review-controls">
                    <label className="review-note-label" htmlFor="reviewer-note-input">
                      Optional note
                    </label>
                    <input
                      id="reviewer-note-input"
                      type="text"
                      className="review-note-input"
                      placeholder="Why are you confirming or overriding this verdict?"
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                      disabled={submitting}
                    />
                    <div className="review-btn-row">
                      <button
                        type="button"
                        className="btn-confirm"
                        onClick={handleConfirm}
                        disabled={submitting}
                      >
                        {submitting ? "Saving…" : "Confirm Verdict"}
                      </button>

                      <div className="override-group">
                        <label htmlFor="override-label-select" className="sr-only">
                          Override label
                        </label>
                        <select
                          id="override-label-select"
                          className="override-select"
                          value={overrideLabel}
                          onChange={(e) => setOverrideLabel(e.target.value as VerdictLabel)}
                          disabled={submitting}
                        >
                          {overrideOptions.map((lbl) => (
                            <option key={lbl} value={lbl}>
                              {LABEL_DISPLAY_NAMES[lbl]}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className="btn-override"
                          onClick={handleOverride}
                          disabled={submitting}
                        >
                          {submitting ? "Saving…" : "Override"}
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="reviewed-banner" role="status">
                    <strong>Reviewed ({verdict.human_review_state})</strong>
                    {lastOutcome?.review.original_label &&
                      lastOutcome.review.action === "override" && (
                        <span>
                          {" "}
                          · Agent originally predicted{" "}
                          {LABEL_DISPLAY_NAMES[lastOutcome.review.original_label]}
                        </span>
                      )}
                    {lastOutcome?.review.note && (
                      <p className="reviewed-note">Note: {lastOutcome.review.note}</p>
                    )}
                  </div>
                )}

                {reviewError && (
                  <p className="review-error" role="alert">
                    {reviewError}
                  </p>
                )}

                {lastOutcome && lastOutcome.weights_updated && (
                  <div className="weights-diff-box">
                    <p className="weights-diff-title">
                      Tool weights updated: v{lastOutcome.version_before} → v
                      {lastOutcome.version_after}
                    </p>
                    <table className="variant-table">
                      <thead>
                        <tr>
                          <th>Tool</th>
                          <th>Before</th>
                          <th>After</th>
                          <th>Outcome</th>
                        </tr>
                      </thead>
                      <tbody>
                        {lastOutcome.weight_changes.map((wc) => (
                          <tr key={wc.tool}>
                            <td>
                              <code>{wc.tool}</code>
                            </td>
                            <td>{wc.before.toFixed(2)}</td>
                            <td>{wc.after.toFixed(2)}</td>
                            <td>
                              <span
                                className={
                                  wc.delta > 0
                                    ? "delta-pos"
                                    : wc.delta < 0
                                      ? "delta-neg"
                                      : "muted-meta"
                                }
                              >
                                {wc.outcome} (
                                {wc.delta >= 0 ? `+${wc.delta.toFixed(2)}` : wc.delta.toFixed(2)})
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              <section className="proof-section">
                <h3 className="section-heading">Weighted Evidence ({verdict.evidence.length})</h3>
                {verdict.evidence.length === 0 ? (
                  <p className="muted-meta">No directional tool evidence recorded.</p>
                ) : (
                  <ul className="evidence-list">
                    {verdict.evidence.map((ev, idx) => (
                      <li key={`${ev.tool}-${idx}`} className="evidence-item">
                        <div className="evidence-top">
                          <span className="tool-tag">{ev.tool}</span>
                          <span className="muted-meta">weight {ev.weight.toFixed(2)}</span>
                        </div>
                        <p className="evidence-finding">{ev.finding}</p>
                        {ev.note && <p className="evidence-note">{ev.note}</p>}
                      </li>
                    ))}
                  </ul>
                )}
              </section>

              <section className="proof-section">
                <h3 className="section-heading">Adversarial Self-Check</h3>
                {verdict.self_check.ran_perturbation_test ? (
                  <>
                    <div className="self-check-meta">
                      <span>
                        Baseline score:{" "}
                        {verdict.self_check.baseline_classifier_score !== null
                          ? `${Math.round(verdict.self_check.baseline_classifier_score * 100)}%`
                          : "—"}
                      </span>
                      <span>
                        Flipped:{" "}
                        {verdict.self_check.flipped_variants.length > 0
                          ? verdict.self_check.flipped_variants.join(", ")
                          : "None (robust)"}
                      </span>
                    </div>
                    {verdict.self_check.variants.length > 0 && (
                      <table className="variant-table">
                        <thead>
                          <tr>
                            <th>Variant</th>
                            <th>Classifier</th>
                            <th>Resulting Label</th>
                            <th>Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {verdict.self_check.variants.map((v) => (
                            <tr key={v.variant}>
                              <td>
                                <code>{v.variant}</code>
                              </td>
                              <td>{Math.round(v.classifier_score * 100)}%</td>
                              <td>{LABEL_DISPLAY_NAMES[v.resulting_label]}</td>
                              <td>
                                <span
                                  className={v.flipped ? "variant-flipped" : "variant-stable"}
                                >
                                  {v.flipped ? "FLIPPED" : "STABLE"}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </>
                ) : (
                  <p className="muted-meta">
                    Perturbation test skipped:{" "}
                    {verdict.self_check.skipped_reason ?? "not applicable"}.
                  </p>
                )}

                {verdict.self_check.notes.length > 0 && (
                  <ul className="notes-list">
                    {verdict.self_check.notes.map((n, i) => (
                      <li key={i}>{n}</li>
                    ))}
                  </ul>
                )}
              </section>
            </>
          ) : (
            <section className="proof-section">
              <p className="muted-meta">
                This post has not reached a final verdict yet (status:{" "}
                <strong>{activePost?.pipeline_status}</strong>).
              </p>
            </section>
          )}

          {postLogs.length > 0 && (
            <details className="proof-section">
              <summary className="section-heading clickable-summary">
                Execution Trace ({postLogs.length} steps)
              </summary>
              <ul className="trace-list">
                {postLogs.map((l) => (
                  <li key={`${l.post_id}:${l.step_sequence}`} className="trace-item">
                    <span className="step-seq">step {l.step_sequence}</span>
                    <span className="tool-tag">{l.tool_name}</span>
                    <span className="muted-meta">{formatTimeShort(l.executed_at)}</span>
                    {l.agent_reasoning && <p className="log-reasoning">{l.agent_reasoning}</p>}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      </aside>
    </div>
  );
}
