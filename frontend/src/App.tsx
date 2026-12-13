import { useMemo, useState } from "react";
import { AgentLogPanel } from "./components/AgentLogPanel";
import { CampaignsView } from "./components/CampaignsView";
import { FeedPanel } from "./components/FeedPanel";
import { ProofCard } from "./components/ProofCard";
import { ProvenanceGraph } from "./components/ProvenanceGraph";
import { QueuePanel } from "./components/QueuePanel";
import { ToolWeightsPanel } from "./components/ToolWeightsPanel";
import { formatTimeShort } from "./labels";
import { useLiveDashboard, type DashboardFixtureOverride } from "./useLiveDashboard";

type ActiveTab = "triage" | "campaigns" | "provenance" | "weights";

export interface AppProps {
  fixture?: DashboardFixtureOverride;
}

export function App({ fixture }: AppProps) {
  const { data, connectionState, lastSyncedAt, llmProvider, retryNow, submitReview } =
    useLiveDashboard(fixture);

  const [activeTab, setActiveTab] = useState<ActiveTab>("triage");
  const [selectedPostId, setSelectedPostId] = useState<string | null>(null);
  const [logFilterPostId, setLogFilterPostId] = useState<string | null>(null);

  const selectedVerdict = useMemo(
    () => (selectedPostId ? data.queue.find((v) => v.post_id === selectedPostId) ?? null : null),
    [data.queue, selectedPostId],
  );

  const selectedPost = useMemo(() => {
    if (!selectedPostId) return null;
    return (
      selectedVerdict?.post ??
      data.posts.find((p) => p.post_id === selectedPostId) ??
      null
    );
  }, [data.posts, selectedPostId, selectedVerdict]);

  const handleOpenPost = (postId: string) => {
    setSelectedPostId(postId);
    setLogFilterPostId(postId);
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            X
          </div>
          <div>
            <h1 className="brand-title">Xpose</h1>
            <p className="brand-sub">Autonomous Verification · {llmProvider}</p>
          </div>
        </div>

        <nav className="tab-nav" aria-label="Dashboard views">
          <button
            type="button"
            className={`tab-btn ${activeTab === "triage" ? "is-active" : ""}`}
            onClick={() => setActiveTab("triage")}
          >
            Triage &amp; Queue
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "campaigns" ? "is-active" : ""}`}
            onClick={() => setActiveTab("campaigns")}
          >
            Campaign Alerts ({data.campaigns.length})
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "provenance" ? "is-active" : ""}`}
            onClick={() => setActiveTab("provenance")}
          >
            Provenance Graph ({data.provenance.edges.length})
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "weights" ? "is-active" : ""}`}
            onClick={() => setActiveTab("weights")}
          >
            Weights v{data.toolWeights.active_version}
          </button>
        </nav>

        <div className="header-right">
          <div className="stats-strip" aria-label="Pipeline counts">
            <span className="stat-chip">Posts {data.stats.total_posts}</span>
            <span className="stat-chip stat-flagged">Flagged {data.stats.flagged_count}</span>
            <span className="stat-chip stat-uncertain">
              Uncertain {data.stats.uncertain_count}
            </span>
            <span className="stat-chip stat-fragile">Fragile {data.stats.fragile_count}</span>
          </div>

          <div
            className={`conn-pill conn-${connectionState}`}
            title={lastSyncedAt ? `Last synced ${formatTimeShort(lastSyncedAt)}` : "Connecting"}
          >
            <span className="conn-dot" aria-hidden="true" />
            {connectionState === "live" && "Live"}
            {connectionState === "connecting" && "Connecting"}
            {connectionState === "offline" && "Offline"}
            {connectionState === "db_unavailable" && "DB Unavailable"}
          </div>
        </div>
      </header>

      {(connectionState === "offline" || connectionState === "db_unavailable") && (
        <div className="offline-banner" role="alert">
          <span>
            {connectionState === "offline"
              ? "Backend offline — reconnecting automatically… Showing last synced state."
              : "Database unavailable — retrying automatically…"}
          </span>
          <button type="button" className="retry-btn" onClick={retryNow}>
            Retry now
          </button>
        </div>
      )}

      <main className="main-content">
        {activeTab === "triage" && (
          <div className="triage-grid">
            <FeedPanel
              posts={data.posts}
              selectedPostId={selectedPostId}
              onSelectPost={handleOpenPost}
            />
            <QueuePanel
              queue={data.queue}
              selectedPostId={selectedPostId}
              onSelectVerdict={handleOpenPost}
            />
            <AgentLogPanel
              logs={data.logs}
              filterPostId={logFilterPostId}
              onClearFilter={() => setLogFilterPostId(null)}
              onSelectPost={handleOpenPost}
            />
          </div>
        )}

        {activeTab === "campaigns" && (
          <CampaignsView campaigns={data.campaigns} onSelectPost={handleOpenPost} />
        )}

        {activeTab === "provenance" && (
          <ProvenanceGraph
            graph={data.provenance}
            selectedPostId={selectedPostId}
            onSelectPost={handleOpenPost}
          />
        )}

        {activeTab === "weights" && <ToolWeightsPanel toolWeights={data.toolWeights} />}
      </main>

      <ProofCard
        verdict={selectedVerdict}
        post={selectedPost}
        logs={data.logs}
        isOpen={selectedPostId !== null && (selectedVerdict !== null || selectedPost !== null)}
        onClose={() => setSelectedPostId(null)}
        onSubmitReview={submitReview}
      />
    </div>
  );
}

export default App;
