import { LABEL_DISPLAY_NAMES, getVerdictTheme, shortId } from "../labels";
import type { ProvenanceGraphResponse, ProvenanceNode } from "../types";

interface ProvenanceGraphProps {
  graph: ProvenanceGraphResponse;
  selectedPostId: string | null;
  onSelectPost: (postId: string) => void;
}

interface PositionedNode {
  node: ProvenanceNode;
  x: number;
  y: number;
}

function layoutGraph(graph: ProvenanceGraphResponse): {
  positioned: Map<string, PositionedNode>;
  width: number;
  height: number;
} {
  const positioned = new Map<string, PositionedNode>();
  if (graph.nodes.length === 0) {
    return { positioned, width: 760, height: 360 };
  }

  // Group nodes into connected components via BFS so each lineage cluster has clean rows
  const adj = new Map<string, Set<string>>();
  for (const n of graph.nodes) {
    adj.set(n.post_id, new Set());
  }
  for (const e of graph.edges) {
    adj.get(e.source_post)?.add(e.target_post);
    adj.get(e.target_post)?.add(e.source_post);
  }

  const visited = new Set<string>();
  const components: ProvenanceNode[][] = [];
  const nodeById = new Map(graph.nodes.map((n) => [n.post_id, n]));

  for (const n of graph.nodes) {
    if (visited.has(n.post_id)) continue;
    const comp: ProvenanceNode[] = [];
    const queue = [n.post_id];
    visited.add(n.post_id);
    while (queue.length > 0) {
      const curr = queue.shift()!;
      const node = nodeById.get(curr);
      if (node) comp.push(node);
      for (const nxt of adj.get(curr) ?? []) {
        if (!visited.has(nxt)) {
          visited.add(nxt);
          queue.push(nxt);
        }
      }
    }
    comp.sort((a, b) => Date.parse(a.ingested_at) - Date.parse(b.ingested_at));
    components.push(comp);
  }

  const colWidth = 210;
  const rowHeight = 128;
  const padX = 115;
  const padY = 74;
  let maxCols = 1;

  components.forEach((comp, rowIdx) => {
    maxCols = Math.max(maxCols, comp.length);
    comp.forEach((node, colIdx) => {
      positioned.set(node.post_id, {
        node,
        x: padX + colIdx * colWidth,
        y: padY + rowIdx * rowHeight,
      });
    });
  });

  const width = Math.max(760, padX * 2 + (maxCols - 1) * colWidth);
  const height = Math.max(360, padY * 2 + (components.length - 1) * rowHeight);
  return { positioned, width, height };
}

export function ProvenanceGraph({ graph, selectedPostId, onSelectPost }: ProvenanceGraphProps) {
  const { positioned, width, height } = layoutGraph(graph);

  return (
    <section className="panel full-height-panel" aria-labelledby="provenance-heading">
      <header className="panel-header">
        <div>
          <h2 id="provenance-heading" className="panel-title">
            Provenance Lineage Graph
          </h2>
          <p className="panel-subtitle">
            Duplicate (solid) and edited-copy (dashed) links colored strictly by agent verdict
          </p>
        </div>
        <div className="legend-row">
          <span className="legend-dot legend-ai">AI Generated</span>
          <span className="legend-dot legend-manipulated">Manipulated</span>
          <span className="legend-dot legend-misleading">Misleading</span>
          <span className="legend-dot legend-uncertain">Uncertain</span>
          <span className="legend-dot legend-authentic">Authentic</span>
          <span className="legend-dot legend-unjudged">Pending</span>
        </div>
      </header>

      <div className="panel-scroll">
        {graph.nodes.length === 0 || graph.edges.length === 0 ? (
          <div className="empty-state">
            <p className="empty-title">No provenance links recorded yet</p>
            <p className="empty-hint">
              When posts share perceptual hash matches (duplicates or edited copies), their lineage
              graph renders here.
            </p>
          </div>
        ) : (
          <div className="svg-graph-wrap">
            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="provenance-svg"
              role="img"
              aria-label="Provenance relationship graph between posts"
            >
              <defs>
                <marker
                  id="arrow-head"
                  viewBox="0 0 10 10"
                  refX="28"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8" />
                </marker>
              </defs>

              {graph.edges.map((edge) => {
                const src = positioned.get(edge.source_post);
                const dst = positioned.get(edge.target_post);
                if (!src || !dst) return null;
                const midX = (src.x + dst.x) / 2;
                const midY = (src.y + dst.y) / 2 - 12;
                const isEdited = edge.relation === "edited_copy";
                return (
                  <g key={`${edge.source_post}->${edge.target_post}`}>
                    <line
                      x1={src.x}
                      y1={src.y}
                      x2={dst.x}
                      y2={dst.y}
                      stroke={isEdited ? "#fb923c" : "#60a5fa"}
                      strokeWidth={2}
                      strokeDasharray={isEdited ? "6 4" : undefined}
                      markerEnd="url(#arrow-head)"
                    />
                    <text x={midX} y={midY} textAnchor="middle" className="edge-label">
                      {edge.relation} (d={edge.hash_distance})
                    </text>
                  </g>
                );
              })}

              {Array.from(positioned.values()).map(({ node, x, y }) => {
                const theme = getVerdictTheme(node.verdict_label);
                const isSelected = node.post_id === selectedPostId;
                return (
                  <g
                    key={node.post_id}
                    transform={`translate(${x}, ${y})`}
                    className="graph-node"
                    role="button"
                    tabIndex={0}
                    onClick={() => onSelectPost(node.post_id)}
                    onKeyDown={(ev) => {
                      if (ev.key === "Enter" || ev.key === " ") {
                        ev.preventDefault();
                        onSelectPost(node.post_id);
                      }
                    }}
                  >
                    <rect
                      x={-84}
                      y={-32}
                      width={168}
                      height={64}
                      rx={10}
                      fill={theme.nodeFill}
                      stroke={isSelected ? "#ffffff" : theme.nodeStroke}
                      strokeWidth={isSelected ? 3 : 2}
                    />
                    <text
                      x={0}
                      y={-8}
                      textAnchor="middle"
                      fill={theme.nodeText}
                      className="node-title"
                    >
                      {node.author_handle}
                    </text>
                    <text
                      x={0}
                      y={10}
                      textAnchor="middle"
                      fill={theme.nodeText}
                      className="node-sub"
                    >
                      {node.verdict_label
                        ? LABEL_DISPLAY_NAMES[node.verdict_label]
                        : node.pipeline_status}
                    </text>
                    <text x={0} y={24} textAnchor="middle" fill="#cbd5e1" className="node-id">
                      #{shortId(node.post_id)} · {node.platform_type}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        )}
      </div>
    </section>
  );
}
