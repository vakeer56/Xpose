import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import type { DashboardDataState, PublicPost, PublicVerdict } from "../types";

const SAMPLE_POST_AI: PublicPost = {
  post_id: "post_ai_001",
  platform_type: "social",
  author_handle: "@new_bot_01",
  author_followers: 14,
  account_age_days: 2,
  caption: "Emergency dam burst flood footage",
  media_type: "image",
  has_media: true,
  media_url: "/api/media/post_ai_001",
  engagement_count: 850,
  ingested_at: "2026-12-13T08:00:00.000Z",
  pipeline_status: "COMPLETED",
  triage_score: 0.82,
  verdict_summary: {
    label: "AI_GENERATED",
    confidence: 0.89,
    priority_score: 0.91,
    abstained: false,
    fragile: true,
    human_review_state: "PENDING",
  },
};

const SAMPLE_POST_UNCERTAIN: PublicPost = {
  post_id: "post_unc_002",
  platform_type: "messaging",
  author_handle: "@night_witness",
  author_followers: 180,
  account_age_days: 90,
  caption: "Low light street video",
  media_type: "text",
  has_media: false,
  media_url: null,
  engagement_count: 60,
  ingested_at: "2026-12-13T08:00:10.000Z",
  pipeline_status: "COMPLETED",
  triage_score: 0.45,
  verdict_summary: {
    label: "UNCERTAIN",
    confidence: 0.51,
    priority_score: 0.54,
    abstained: true,
    fragile: false,
    human_review_state: "PENDING",
  },
};

const SAMPLE_VERDICT_AI: PublicVerdict = {
  verdict_id: "verd_ai_001",
  post_id: "post_ai_001",
  label: "AI_GENERATED",
  confidence: 0.89,
  priority: 0.91,
  priority_score: 0.91,
  summary: "Synthetic AI generation tags corroborated by pixel classifier.",
  evidence: [
    {
      tool: "metadata",
      finding: "Explicit trainedAlgorithmicMedia marker",
      weight: 0.9,
      note: "",
    },
  ],
  abstained: false,
  fragile: true,
  self_check: {
    ran_perturbation_test: true,
    skipped_reason: null,
    baseline_label: "AI_GENERATED",
    baseline_classifier_score: 0.88,
    variants: [
      {
        variant: "jpeg_q65",
        classifier_score: 0.34,
        resulting_label: "UNCERTAIN",
        flipped: true,
      },
    ],
    flipped_variants: ["jpeg_q65"],
    confidence_penalty: 0.15,
    notes: ["jpeg_q65 flipped baseline label"],
  },
  counterfactual: "Consistent camera EXIF would reduce synthetic confidence.",
  human_review_state: "PENDING",
  decided_at: "2026-12-13T08:00:05.000Z",
  post: SAMPLE_POST_AI,
};

const SAMPLE_VERDICT_UNCERTAIN: PublicVerdict = {
  verdict_id: "verd_unc_002",
  post_id: "post_unc_002",
  label: "UNCERTAIN",
  confidence: 0.51,
  priority: 0.54,
  priority_score: 0.54,
  summary: "Insufficient directional forensic signal; abstaining.",
  evidence: [],
  abstained: true,
  fragile: false,
  self_check: {
    ran_perturbation_test: false,
    skipped_reason: "no_decodable_media",
    baseline_label: null,
    baseline_classifier_score: null,
    variants: [],
    flipped_variants: [],
    confidence_penalty: 0,
    notes: [],
  },
  counterfactual: "Corroborating media or trusted fact evidence would resolve this.",
  human_review_state: "PENDING",
  decided_at: "2026-12-13T08:00:15.000Z",
  post: SAMPLE_POST_UNCERTAIN,
};

const FIXTURE_DATA: Partial<DashboardDataState> = {
  stats: {
    total_posts: 2,
    new_count: 0,
    triaged_safe_count: 0,
    investigating_count: 0,
    completed_count: 2,
    flagged_count: 1,
    uncertain_count: 1,
    authentic_count: 0,
    fragile_count: 1,
    active_campaigns: 0,
    verdict_counts: { AI_GENERATED: 1, UNCERTAIN: 1 },
  },
  posts: [SAMPLE_POST_AI, SAMPLE_POST_UNCERTAIN],
  queue: [SAMPLE_VERDICT_UNCERTAIN, SAMPLE_VERDICT_AI], // intentionally unsorted to test client sort
  logs: [],
  campaigns: [],
  provenance: { nodes: [], edges: [] },
};

describe("Xpose Dashboard smoke tests", () => {
  it("renders clear empty state when no posts exist yet", () => {
    render(<App fixture={{ data: {}, connectionState: "live" }} />);
    expect(screen.getByText("Start the simulator to see the feed")).toBeInTheDocument();
  });

  it("renders ranked queue with plain-language meanings, percentage confidence, UNCERTAIN copy, and read-only Proof Card", () => {
    render(<App fixture={{ data: FIXTURE_DATA, connectionState: "live" }} />);

    const queueRegion = screen.getByRole("region", { name: "Ranked Reviewer Queue" });
    const queueButtons = within(queueRegion).getAllByRole("button");
    expect(queueButtons).toHaveLength(2);
    // AI_GENERATED ranks ahead of UNCERTAIN
    expect(queueButtons[0]).toHaveTextContent("AI Generated");
    expect(queueButtons[0]).toHaveTextContent("Created by an AI tool");
    expect(queueButtons[0]).toHaveTextContent("Confidence 89%");
    expect(queueButtons[0]).toHaveTextContent("FRAGILE");
    expect(queueButtons[0]).toHaveTextContent("PENDING");

    expect(queueButtons[1]).toHaveTextContent("Uncertain");
    expect(queueButtons[1]).toHaveTextContent("The agent chose not to guess");

    // Phase 7 confirm/override controls must NOT exist
    expect(screen.queryByRole("button", { name: /confirm/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /override/i })).not.toBeInTheDocument();

    // Open Proof Card on flagged item
    fireEvent.click(queueButtons[0]);
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Created by an AI tool")).toBeInTheDocument();
    expect(
      within(dialog).getByText("Synthetic AI generation tags corroborated by pixel classifier."),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText("Consistent camera EXIF would reduce synthetic confidence."),
    ).toBeInTheDocument();
    expect(within(dialog).getByText("jpeg_q65")).toBeInTheDocument();
    expect(within(dialog).getByText("FLIPPED")).toBeInTheDocument();
  });

  it("displays offline reconnect banner while preserving rendered queue data", () => {
    const onRetry = vi.fn();
    render(
      <App
        fixture={{
          data: FIXTURE_DATA,
          connectionState: "offline",
          onRetry,
        }}
      />,
    );

    expect(
      screen.getByText(/Backend offline — reconnecting automatically/i),
    ).toBeInTheDocument();
    expect(screen.getByText("Created by an AI tool")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Retry now" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});
