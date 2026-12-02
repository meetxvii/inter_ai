"use client";

import type { Tree } from "@/lib/ml/tree";

/** Tree as a node-link diagram. Labels shown while the tree is small; dots once it gets big. */
export function TreeDiagram({ tree, highlight }: { tree: Tree; highlight: number | null }) {
  // x position: leaves left→right in order, parents centred over children.
  const pos = new Map<number, { x: number; y: number }>();
  let nextLeaf = 0;
  const place = (id: number): number => {
    const n = tree.nodes[id];
    const x = n.split ? (place(n.split.left) + place(n.split.right)) / 2 : nextLeaf++;
    pos.set(id, { x, y: n.depth });
    return x;
  };
  place(0);
  const leaves = Math.max(1, nextLeaf);
  const depth = Math.max(...tree.nodes.map((n) => n.depth));
  const labelled = tree.nodes.length <= 21;
  const W = 400;
  const rowH = labelled ? 58 : 34;
  const H = Math.max(80, (depth + 1) * rowH + 24);
  const px = (x: number) => (leaves === 1 ? W / 2 : 28 + (x / (leaves - 1)) * (W - 56));
  const py = (y: number) => 22 + y * rowH;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={`Decision tree with ${tree.nodes.length} nodes and depth ${depth}`}>
      {tree.nodes.map((n) =>
        n.split
          ? [n.split.left, n.split.right].map((c) => (
              <line key={`${n.id}-${c}`} x1={px(pos.get(n.id)!.x)} y1={py(pos.get(n.id)!.y)} x2={px(pos.get(c)!.x)} y2={py(pos.get(c)!.y)} stroke="var(--rule)" strokeWidth={1.5} />
            ))
          : null,
      )}
      {tree.nodes.map((n) => {
        const p = pos.get(n.id)!;
        const isLeaf = !n.split;
        const color = n.value >= 0.5 ? "var(--fwd)" : "var(--bwd)";
        const hot = n.id === highlight;
        return (
          <g key={n.id}>
            <title>{n.split ? `${n.samples.length} points: split on ${n.split.feature === 0 ? "x" : "y"} ≤ ${n.split.threshold.toFixed(2)}` : `Leaf: ${n.samples.length} points, ${(n.value * 100).toFixed(0)}% class 1`}</title>
            <circle
              cx={px(p.x)}
              cy={py(p.y)}
              r={labelled ? 7 : 4}
              fill={isLeaf ? color : "var(--paper-raised)"}
              fillOpacity={isLeaf ? 0.35 + Math.abs(n.value - 0.5) * 1.3 : 1}
              stroke={hot ? "var(--ink)" : isLeaf ? color : "var(--ink-faint)"}
              strokeWidth={hot ? 3 : 1.5}
            />
            {labelled && (
              <text x={px(p.x)} y={py(p.y) + 20} textAnchor="middle" fontSize="11" fill={hot ? "var(--ink)" : "var(--ink-soft)"} fontWeight={hot ? 700 : 400}>
                {n.split ? `${n.split.feature === 0 ? "x" : "y"} ≤ ${n.split.threshold.toFixed(2)}` : `${(n.value * 100).toFixed(0)}%`}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
