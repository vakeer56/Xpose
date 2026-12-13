import { useCallback, useEffect, useRef, useState } from "react";
import { compareQueueItems, getSeverityRank } from "./labels";
import {
  DEFAULT_TOOL_WEIGHTS,
  EMPTY_DASHBOARD_STATE,
  upsertCampaignInState,
  upsertLogInState,
  upsertPostInState,
  upsertProvenanceEdgeInState,
  upsertVerdictInState,
} from "./state";
import type {
  ConnectionState,
  DashboardDataState,
  DashboardStats,
  HealthResponse,
  ProvenanceGraphResponse,
  PublicAgentLog,
  PublicCampaign,
  PublicPost,
  PublicProvenanceEdge,
  PublicVerdict,
  ReviewAction,
  ReviewResponse,
  ToolWeightsSnapshotResponse,
  VerdictLabel,
} from "./types";

export interface ReviewSubmitInput {
  verdictId: string;
  action: ReviewAction;
  newLabel?: VerdictLabel;
  note?: string;
}

export interface DashboardFixtureOverride {
  data?: Partial<DashboardDataState>;
  connectionState?: ConnectionState;
  lastSyncedAt?: string | null;
  onRetry?: () => void;
  onSubmitReview?: (input: ReviewSubmitInput) => Promise<ReviewResponse> | ReviewResponse;
}

export interface LiveDashboardHandle {
  data: DashboardDataState;
  connectionState: ConnectionState;
  lastSyncedAt: string | null;
  llmProvider: string;
  retryNow: () => void;
  submitReview: (input: ReviewSubmitInput) => Promise<ReviewResponse>;
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";
const BACKOFF_STEPS_MS = [1000, 2000, 4000, 8000, 10000];

function buildInitialData(partial?: Partial<DashboardDataState>): DashboardDataState {
  if (!partial) return EMPTY_DASHBOARD_STATE;
  const queue = [...(partial.queue ?? [])].sort(compareQueueItems);
  const campaigns = [...(partial.campaigns ?? [])].sort((a, b) => {
    const sev = getSeverityRank(a.severity) - getSeverityRank(b.severity);
    if (sev !== 0) return sev;
    return Date.parse(b.last_seen) - Date.parse(a.last_seen);
  });
  return {
    stats: partial.stats ?? EMPTY_DASHBOARD_STATE.stats,
    posts: partial.posts ?? EMPTY_DASHBOARD_STATE.posts,
    logs: partial.logs ?? EMPTY_DASHBOARD_STATE.logs,
    queue,
    campaigns,
    provenance: partial.provenance ?? EMPTY_DASHBOARD_STATE.provenance,
    toolWeights: partial.toolWeights ?? DEFAULT_TOOL_WEIGHTS,
  };
}

async function fetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} on ${path}`);
  }
  return (await response.json()) as T;
}

export function useLiveDashboard(fixture?: DashboardFixtureOverride): LiveDashboardHandle {
  const [data, setData] = useState<DashboardDataState>(() => buildInitialData(fixture?.data));
  const [connectionState, setConnectionState] = useState<ConnectionState>(
    fixture?.connectionState ?? "connecting",
  );
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(
    fixture?.lastSyncedAt ?? null,
  );
  const [llmProvider, setLlmProvider] = useState<string>("mock");

  const esRef = useRef<EventSource | null>(null);
  const timerRef = useRef<number | null>(null);
  const attemptRef = useRef<number>(0);
  const mountedRef = useRef<boolean>(true);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!fixture) return;
    setData(buildInitialData(fixture.data));
    if (fixture.connectionState) {
      setConnectionState(fixture.connectionState);
    }
    if (fixture.lastSyncedAt !== undefined) {
      setLastSyncedAt(fixture.lastSyncedAt);
    }
  }, [fixture]);

  const clearReconnectTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const closeEventSource = useCallback(() => {
    if (esRef.current !== null) {
      esRef.current.close();
      esRef.current = null;
    }
  }, []);

  const syncAndConnectRef = useRef<() => Promise<void>>(async () => {});

  const scheduleReconnect = useCallback(() => {
    clearReconnectTimer();
    const idx = Math.min(attemptRef.current, BACKOFF_STEPS_MS.length - 1);
    const delay = BACKOFF_STEPS_MS[idx];
    attemptRef.current += 1;
    timerRef.current = window.setTimeout(() => {
      if (mountedRef.current) {
        void syncAndConnectRef.current();
      }
    }, delay);
  }, [clearReconnectTimer]);

  const openStream = useCallback(() => {
    closeEventSource();
    if (typeof EventSource === "undefined") {
      return;
    }
    const es = new EventSource(`${API_BASE}/api/stream`);
    esRef.current = es;

    es.onopen = () => {
      if (!mountedRef.current) return;
      attemptRef.current = 0;
    };

    es.addEventListener("heartbeat", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      try {
        const payload = JSON.parse(ev.data) as { db?: string; ts?: string };
        setLastSyncedAt(payload.ts ?? new Date().toISOString());
        if (payload.db === "unavailable") {
          setConnectionState("db_unavailable");
        } else {
          setConnectionState("live");
        }
      } catch {
        setConnectionState("live");
      }
    });

    es.addEventListener("post", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      const post = JSON.parse(ev.data) as PublicPost;
      setData((prev) => upsertPostInState(prev, post));
      setLastSyncedAt(new Date().toISOString());
      setConnectionState("live");
    });

    es.addEventListener("agent_log", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      const logRow = JSON.parse(ev.data) as PublicAgentLog;
      setData((prev) => upsertLogInState(prev, logRow));
      setLastSyncedAt(new Date().toISOString());
    });

    es.addEventListener("verdict", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      const verdict = JSON.parse(ev.data) as PublicVerdict;
      setData((prev) => upsertVerdictInState(prev, verdict));
      setLastSyncedAt(new Date().toISOString());
      setConnectionState("live");
    });

    es.addEventListener("campaign", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      const campaign = JSON.parse(ev.data) as PublicCampaign;
      setData((prev) => upsertCampaignInState(prev, campaign));
      setLastSyncedAt(new Date().toISOString());
    });

    es.addEventListener("provenance_edge", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      const edge = JSON.parse(ev.data) as PublicProvenanceEdge;
      setData((prev) => upsertProvenanceEdgeInState(prev, edge));
      setLastSyncedAt(new Date().toISOString());
    });

    es.addEventListener("tool_weights", (ev: MessageEvent<string>) => {
      if (!mountedRef.current) return;
      const tw = JSON.parse(ev.data) as ToolWeightsSnapshotResponse;
      setData((prev) => ({ ...prev, toolWeights: tw }));
      setLastSyncedAt(new Date().toISOString());
    });

    es.onerror = () => {
      if (!mountedRef.current) return;
      closeEventSource();
      setConnectionState("offline");
      scheduleReconnect();
    };
  }, [closeEventSource, scheduleReconnect]);

  const syncAndConnect = useCallback(async () => {
    if (fixture) {
      fixture.onRetry?.();
      return;
    }
    clearReconnectTimer();
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const health = await fetchJson<HealthResponse>("/health", controller.signal);
      if (!mountedRef.current) return;
      setLlmProvider(health.llm_provider || "mock");

      if (health.db !== "ok") {
        closeEventSource();
        setConnectionState("db_unavailable");
        scheduleReconnect();
        return;
      }

      // Open SSE first so its baseline snapshot precedes or overlaps the REST snapshot fetch;
      // snapshot-compatible ID merging guarantees zero missed updates and zero duplicates.
      openStream();

      const [stats, posts, logs, queue, campaigns, provenance, toolWeights] = await Promise.all([
        fetchJson<DashboardStats>("/api/stats", controller.signal),
        fetchJson<PublicPost[]>("/api/posts?limit=80", controller.signal),
        fetchJson<PublicAgentLog[]>("/api/logs?limit=120", controller.signal),
        fetchJson<PublicVerdict[]>("/api/queue?limit=100", controller.signal),
        fetchJson<PublicCampaign[]>("/api/campaigns?limit=50", controller.signal),
        fetchJson<ProvenanceGraphResponse>("/api/provenance?limit=150", controller.signal),
        fetchJson<ToolWeightsSnapshotResponse>("/api/tool-weights", controller.signal),
      ]);
      if (!mountedRef.current) return;

      const sortedQueue = [...queue].sort(compareQueueItems);
      const sortedCampaigns = [...campaigns].sort((a, b) => {
        const sev = getSeverityRank(a.severity) - getSeverityRank(b.severity);
        if (sev !== 0) return sev;
        return Date.parse(b.last_seen) - Date.parse(a.last_seen);
      });

      setData({
        stats,
        posts,
        logs: logs.filter((l) => l.tool_name !== "__claim__"),
        queue: sortedQueue,
        campaigns: sortedCampaigns,
        provenance,
        toolWeights,
      });
      attemptRef.current = 0;
      setLastSyncedAt(new Date().toISOString());
      setConnectionState("live");
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      if (!mountedRef.current) return;
      closeEventSource();
      setConnectionState("offline");
      scheduleReconnect();
    }
  }, [clearReconnectTimer, closeEventSource, fixture, openStream, scheduleReconnect]);

  syncAndConnectRef.current = syncAndConnect;

  useEffect(() => {
    mountedRef.current = true;
    if (!fixture) {
      void syncAndConnect();
    }
    return () => {
      mountedRef.current = false;
      clearReconnectTimer();
      closeEventSource();
      abortRef.current?.abort();
    };
  }, [clearReconnectTimer, closeEventSource, fixture, syncAndConnect]);

  const retryNow = useCallback(() => {
    if (fixture) {
      fixture.onRetry?.();
      return;
    }
    attemptRef.current = 0;
    void syncAndConnect();
  }, [fixture, syncAndConnect]);

  const submitReview = useCallback(
    async (input: ReviewSubmitInput): Promise<ReviewResponse> => {
      let result: ReviewResponse;
      if (fixture?.onSubmitReview) {
        result = await fixture.onSubmitReview(input);
      } else {
        const response = await fetch(`${API_BASE}/api/verdicts/${input.verdictId}/review`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
          },
          body: JSON.stringify({
            action: input.action,
            new_label: input.action === "override" ? input.newLabel : null,
            note: input.note ?? "",
          }),
        });
        if (!response.ok) {
          let detail = `HTTP ${response.status}`;
          try {
            const errBody = (await response.json()) as { detail?: string };
            if (errBody.detail) detail = errBody.detail;
          } catch {
            // ignore non-JSON error body
          }
          throw new Error(detail);
        }
        result = (await response.json()) as ReviewResponse;
      }

      setData((prev) => {
        const nextWithVerdict = upsertVerdictInState(prev, result.verdict);
        return {
          ...nextWithVerdict,
          toolWeights: result.tool_weights,
        };
      });
      setLastSyncedAt(new Date().toISOString());
      return result;
    },
    [fixture],
  );

  return {
    data,
    connectionState,
    lastSyncedAt,
    llmProvider,
    retryNow,
    submitReview,
  };
}
