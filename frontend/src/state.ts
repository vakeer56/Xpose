import { compareQueueItems, getSeverityRank, isNonAuthenticLabel } from "./labels";
import type {
  DashboardDataState,
  DashboardStats,
  ProvenanceGraphResponse,
  ProvenanceNode,
  PublicAgentLog,
  PublicCampaign,
  PublicPost,
  PublicProvenanceEdge,
  PublicVerdict,
  ToolWeightsSnapshotResponse,
} from "./types";

export const DEFAULT_TOOL_WEIGHTS: ToolWeightsSnapshotResponse = {
  active_version: 1,
  weights: {
    metadata: 1.0,
    provenance: 1.0,
    classifier: 1.0,
    claim_check: 1.0,
  },
  history: [
    {
      version: 1,
      weights: {
        metadata: 1.0,
        provenance: 1.0,
        classifier: 1.0,
        claim_check: 1.0,
      },
      reason: "initial_default_v1",
      created_at: null,
    },
  ],
};

export const EMPTY_STATS: DashboardStats = {
  total_posts: 0,
  new_count: 0,
  triaged_safe_count: 0,
  investigating_count: 0,
  completed_count: 0,
  flagged_count: 0,
  uncertain_count: 0,
  authentic_count: 0,
  fragile_count: 0,
  active_campaigns: 0,
  verdict_counts: {},
};

export const EMPTY_DASHBOARD_STATE: DashboardDataState = {
  stats: EMPTY_STATS,
  posts: [],
  logs: [],
  queue: [],
  campaigns: [],
  provenance: { nodes: [], edges: [] },
  toolWeights: DEFAULT_TOOL_WEIGHTS,
};

const MAX_POSTS = 160;
const MAX_LOGS = 240;

export function deriveStats(
  posts: PublicPost[],
  queue: PublicVerdict[],
  campaigns: PublicCampaign[],
  previousStats: DashboardStats,
): DashboardStats {
  const totalPosts = Math.max(posts.length, previousStats.total_posts);
  let newCount = 0;
  let triagedSafeCount = 0;
  let investigatingCount = 0;
  let completedCount = 0;

  for (const p of posts) {
    if (p.pipeline_status === "NEW") newCount += 1;
    else if (p.pipeline_status === "TRIAGED_SAFE") triagedSafeCount += 1;
    else if (p.pipeline_status === "INVESTIGATING") investigatingCount += 1;
    else if (p.pipeline_status === "COMPLETED") completedCount += 1;
  }

  const verdictCounts: Record<string, number> = {};
  let flaggedCount = 0;
  let uncertainCount = 0;
  let authenticCount = 0;
  let fragileCount = 0;

  for (const v of queue) {
    verdictCounts[v.label] = (verdictCounts[v.label] ?? 0) + 1;
    if (isNonAuthenticLabel(v.label)) flaggedCount += 1;
    else if (v.label === "UNCERTAIN") uncertainCount += 1;
    else if (v.label === "AUTHENTIC") authenticCount += 1;
    if (v.fragile) fragileCount += 1;
  }

  return {
    total_posts: totalPosts,
    new_count: newCount,
    triaged_safe_count: triagedSafeCount,
    investigating_count: investigatingCount,
    completed_count: completedCount,
    flagged_count: flaggedCount,
    uncertain_count: uncertainCount,
    authentic_count: authenticCount,
    fragile_count: fragileCount,
    active_campaigns: campaigns.length,
    verdict_counts: verdictCounts,
  };
}

export function upsertPostInState(state: DashboardDataState, post: PublicPost): DashboardDataState {
  const byId = new Map(state.posts.map((p) => [p.post_id, p]));
  const existing = byId.get(post.post_id);
  const mergedPost: PublicPost = {
    ...post,
    verdict_summary: post.verdict_summary ?? existing?.verdict_summary ?? null,
  };
  byId.set(post.post_id, mergedPost);

  const posts = Array.from(byId.values())
    .sort((a, b) => Date.parse(b.ingested_at) - Date.parse(a.ingested_at))
    .slice(0, MAX_POSTS);

  // Sync embedded post inside queue & provenance nodes if present
  const queue = state.queue.map((v) =>
    v.post_id === mergedPost.post_id ? { ...v, post: mergedPost } : v,
  );
  const provenanceNodes = state.provenance.nodes.map((n) =>
    n.post_id === mergedPost.post_id
      ? {
          ...n,
          pipeline_status: mergedPost.pipeline_status,
          verdict_label: mergedPost.verdict_summary?.label ?? n.verdict_label,
          confidence: mergedPost.verdict_summary?.confidence ?? n.confidence,
          abstained: mergedPost.verdict_summary?.abstained ?? n.abstained,
        }
      : n,
  );

  const nextProvenance: ProvenanceGraphResponse = {
    nodes: provenanceNodes,
    edges: state.provenance.edges,
  };

  return {
    ...state,
    posts,
    queue,
    provenance: nextProvenance,
    stats: deriveStats(posts, queue, state.campaigns, state.stats),
  };
}

export function upsertLogInState(
  state: DashboardDataState,
  logRow: PublicAgentLog,
): DashboardDataState {
  if (logRow.tool_name === "__claim__") {
    return state;
  }
  const keyOf = (l: PublicAgentLog) => `${l.post_id}:${l.step_sequence}`;
  const byKey = new Map(state.logs.map((l) => [keyOf(l), l]));
  byKey.set(keyOf(logRow), logRow);

  const logs = Array.from(byKey.values())
    .sort((a, b) => {
      const timeDiff = Date.parse(b.executed_at) - Date.parse(a.executed_at);
      if (timeDiff !== 0) return timeDiff;
      return b.step_sequence - a.step_sequence;
    })
    .slice(0, MAX_LOGS);

  return { ...state, logs };
}

export function upsertVerdictInState(
  state: DashboardDataState,
  verdict: PublicVerdict,
): DashboardDataState {
  const byPostId = new Map(state.queue.map((v) => [v.post_id, v]));
  const matchingPost =
    verdict.post ?? state.posts.find((p) => p.post_id === verdict.post_id) ?? null;

  const summary = {
    label: verdict.label,
    confidence: verdict.confidence,
    priority_score: verdict.priority_score,
    abstained: verdict.abstained,
    fragile: verdict.fragile,
    human_review_state: verdict.human_review_state,
  };

  const enrichedPost = matchingPost
    ? { ...matchingPost, verdict_summary: summary }
    : null;

  byPostId.set(verdict.post_id, { ...verdict, post: enrichedPost });
  const queue = Array.from(byPostId.values()).sort(compareQueueItems);

  let posts = state.posts;
  if (enrichedPost) {
    const postMap = new Map(state.posts.map((p) => [p.post_id, p]));
    postMap.set(enrichedPost.post_id, enrichedPost);
    posts = Array.from(postMap.values())
      .sort((a, b) => Date.parse(b.ingested_at) - Date.parse(a.ingested_at))
      .slice(0, MAX_POSTS);
  }

  // Update provenance node label strictly from agent verdict
  const provenanceNodes = state.provenance.nodes.map((n) =>
    n.post_id === verdict.post_id
      ? {
          ...n,
          verdict_label: verdict.label,
          confidence: verdict.confidence,
          abstained: verdict.abstained,
        }
      : n,
  );

  return {
    ...state,
    posts,
    queue,
    provenance: { nodes: provenanceNodes, edges: state.provenance.edges },
    stats: deriveStats(posts, queue, state.campaigns, state.stats),
  };
}

export function upsertCampaignInState(
  state: DashboardDataState,
  campaign: PublicCampaign,
): DashboardDataState {
  const byAnchor = new Map(state.campaigns.map((c) => [c.anchor_post_id, c]));
  byAnchor.set(campaign.anchor_post_id, campaign);

  const campaigns = Array.from(byAnchor.values()).sort((a, b) => {
    const sev = getSeverityRank(a.severity) - getSeverityRank(b.severity);
    if (sev !== 0) return sev;
    return Date.parse(b.last_seen) - Date.parse(a.last_seen);
  });

  return {
    ...state,
    campaigns,
    stats: deriveStats(state.posts, state.queue, campaigns, state.stats),
  };
}

function buildNodeFromPost(
  postId: string,
  posts: PublicPost[],
  queue: PublicVerdict[],
  existing?: ProvenanceNode,
): ProvenanceNode | null {
  const post = posts.find((p) => p.post_id === postId);
  const verdict = queue.find((v) => v.post_id === postId);
  if (!post && !existing) return null;

  if (post) {
    return {
      post_id: post.post_id,
      platform_type: post.platform_type,
      author_handle: post.author_handle,
      account_age_days: post.account_age_days,
      caption: post.caption,
      media_type: post.media_type,
      has_media: post.has_media,
      media_url: post.media_url,
      ingested_at: post.ingested_at,
      pipeline_status: post.pipeline_status,
      verdict_label: verdict?.label ?? post.verdict_summary?.label ?? existing?.verdict_label ?? null,
      confidence:
        verdict?.confidence ?? post.verdict_summary?.confidence ?? existing?.confidence ?? null,
      abstained: verdict?.abstained ?? post.verdict_summary?.abstained ?? existing?.abstained ?? false,
    };
  }
  return existing ?? null;
}

export function upsertProvenanceEdgeInState(
  state: DashboardDataState,
  edge: PublicProvenanceEdge,
): DashboardDataState {
  const edgeKey = (e: PublicProvenanceEdge) => `${e.source_post}->${e.target_post}`;
  const edgeMap = new Map(state.provenance.edges.map((e) => [edgeKey(e), e]));
  edgeMap.set(edgeKey(edge), edge);

  const nodeMap = new Map(state.provenance.nodes.map((n) => [n.post_id, n]));
  for (const pid of [edge.source_post, edge.target_post]) {
    const built = buildNodeFromPost(pid, state.posts, state.queue, nodeMap.get(pid));
    if (built) nodeMap.set(pid, built);
  }

  const nodes = Array.from(nodeMap.values()).sort(
    (a, b) => Date.parse(a.ingested_at) - Date.parse(b.ingested_at),
  );
  const edges = Array.from(edgeMap.values()).sort(
    (a, b) => Date.parse(b.first_seen) - Date.parse(a.first_seen),
  );

  return {
    ...state,
    provenance: { nodes, edges },
  };
}
