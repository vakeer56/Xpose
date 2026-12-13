export type PlatformType = "social" | "messaging" | "video";
export type MediaType = "image" | "video" | "text";
export type PipelineStatus = "NEW" | "TRIAGED_SAFE" | "INVESTIGATING" | "COMPLETED";

export type VerdictLabel =
  | "AUTHENTIC"
  | "MANIPULATED"
  | "AI_GENERATED"
  | "MISLEADING_CONTEXT"
  | "UNCERTAIN";

export type HumanReviewState = "PENDING" | "CONFIRMED" | "OVERRIDDEN";
export type ReviewAction = "confirm" | "override";
export type ProvenanceRelation = "duplicate" | "edited_copy";
export type CampaignSeverity = "low" | "medium" | "high";

export interface WeightChange {
  tool: string;
  before: number;
  after: number;
  delta: number;
  outcome: string;
}

export interface ToolWeightSnapshot {
  version: number;
  weights: Record<string, number>;
  reason: string;
  created_at: string | null;
}

export interface ToolWeightsSnapshotResponse {
  active_version: number;
  weights: Record<string, number>;
  history: ToolWeightSnapshot[];
}

export interface PublicReview {
  review_id: string;
  verdict_id: string;
  action: ReviewAction;
  new_label: VerdictLabel | null;
  original_label: VerdictLabel | null;
  original_confidence: number | null;
  note: string;
  timestamp: string;
}

export interface ReviewResponse {
  review: PublicReview;
  verdict: PublicVerdict;
  idempotent_replay: boolean;
  version_before: number;
  version_after: number;
  weights_updated: boolean;
  weight_changes: WeightChange[];
  tool_weights: ToolWeightsSnapshotResponse;
}

export interface VerdictSummary {
  label: VerdictLabel;
  confidence: number;
  priority_score: number;
  abstained: boolean;
  fragile: boolean;
  human_review_state: HumanReviewState;
}

export interface PublicPost {
  post_id: string;
  platform_type: PlatformType;
  author_handle: string;
  author_followers: number;
  account_age_days: number;
  caption: string;
  media_type: MediaType;
  has_media: boolean;
  media_url: string | null;
  engagement_count: number;
  ingested_at: string;
  pipeline_status: PipelineStatus;
  triage_score: number | null;
  verdict_summary: VerdictSummary | null;
}

export interface PublicAgentLog {
  log_id: string;
  post_id: string;
  step_sequence: number;
  tool_name: string;
  tool_input: Record<string, unknown>;
  tool_output: Record<string, unknown>;
  agent_reasoning: string;
  executed_at: string;
}

export interface Evidence {
  tool: string;
  finding: string;
  weight: number;
  note: string;
}

export interface VariantCheck {
  variant: string;
  classifier_score: number;
  resulting_label: VerdictLabel;
  flipped: boolean;
}

export interface SelfCheckInfo {
  ran_perturbation_test: boolean;
  skipped_reason: string | null;
  baseline_label: VerdictLabel | null;
  baseline_classifier_score: number | null;
  variants: VariantCheck[];
  flipped_variants: string[];
  confidence_penalty: number;
  notes: string[];
}

export interface PublicVerdict {
  verdict_id: string;
  post_id: string;
  label: VerdictLabel;
  confidence: number;
  priority: number;
  priority_score: number;
  summary: string;
  evidence: Evidence[];
  abstained: boolean;
  fragile: boolean;
  self_check: SelfCheckInfo;
  counterfactual: string;
  human_review_state: HumanReviewState;
  decided_at: string;
  post: PublicPost | null;
}

export interface PublicCampaign {
  cluster_id: string;
  anchor_post_id: string;
  post_ids: string[];
  author_handles: string[];
  platform_types: PlatformType[];
  young_account_count: number;
  median_gap_s: number | null;
  verdict_labels: Record<string, VerdictLabel>;
  severity: CampaignSeverity;
  coordination_reason: string;
  first_seen: string;
  last_seen: string;
  updated_at: string;
}

export interface PublicProvenanceEdge {
  source_post: string;
  target_post: string;
  hash_distance: number;
  relation: ProvenanceRelation;
  first_seen: string;
}

export interface ProvenanceNode {
  post_id: string;
  platform_type: PlatformType;
  author_handle: string;
  account_age_days: number;
  caption: string;
  media_type: MediaType;
  has_media: boolean;
  media_url: string | null;
  ingested_at: string;
  pipeline_status: PipelineStatus;
  verdict_label: VerdictLabel | null;
  confidence: number | null;
  abstained: boolean;
}

export interface ProvenanceGraphResponse {
  nodes: ProvenanceNode[];
  edges: PublicProvenanceEdge[];
}

export interface DashboardStats {
  total_posts: number;
  new_count: number;
  triaged_safe_count: number;
  investigating_count: number;
  completed_count: number;
  flagged_count: number;
  uncertain_count: number;
  authentic_count: number;
  fragile_count: number;
  active_campaigns: number;
  verdict_counts: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  db: string;
  llm_provider: string;
}

export type ConnectionState = "connecting" | "live" | "offline" | "db_unavailable";

export interface DashboardDataState {
  stats: DashboardStats;
  posts: PublicPost[];
  logs: PublicAgentLog[];
  queue: PublicVerdict[];
  campaigns: PublicCampaign[];
  provenance: ProvenanceGraphResponse;
  toolWeights: ToolWeightsSnapshotResponse;
}
