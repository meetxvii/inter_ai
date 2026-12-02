"use client";

import { useHydrated } from "@/lib/viz/useHydrated";
import type { Net } from "./algo";

/** Weights as edges: blue positive, orange negative, thickness ∝ |w|. */
export function NetworkDiagram({ net }: { net: Net }) {
  const hydrated = useHydrated(); // edge widths come from weights: render after hydration only
  const sizes = [net.layers[0].nIn, ...net.layers.map((l) => l.nOut)];
  const W = 320;
  const H = 190;
  const padX = 22;
  const padY = 18;
  const colX = (c: number) => padX + (c / (sizes.length - 1)) * (W - 2 * padX);
  const rowY = (n: number, r: number) => {
    const gap = Math.min(26, (H - 2 * padY) / Math.max(1, n - 1));
    return H / 2 + (r - (n - 1) / 2) * gap;
  };
  const maxW = Math.max(0.5, ...net.layers.flatMap((l) => l.W.map(Math.abs)));

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={`Network ${sizes.join("-")}, edges show weights`}>
      {hydrated && net.layers.map((layer, l) =>
        layer.W.map((w, k) => {
          const j = Math.floor(k / layer.nIn);
          const i = k % layer.nIn;
          const mag = Math.abs(w) / maxW;
          return (
            <line
              key={`${l}-${k}`}
              x1={colX(l)}
              y1={rowY(sizes[l], i)}
              x2={colX(l + 1)}
              y2={rowY(sizes[l + 1], j)}
              stroke={w >= 0 ? "var(--fwd)" : "var(--bwd)"}
              strokeWidth={0.6 + mag * 4.4}
              strokeOpacity={0.25 + mag * 0.75}
            />
          );
        }),
      )}
      {sizes.map((n, c) =>
        Array.from({ length: n }, (_, r) => (
          <circle key={`${c}-${r}`} cx={colX(c)} cy={rowY(n, r)} r={6.5} fill="var(--paper-raised)" stroke="var(--ink)" strokeWidth={1.5} />
        )),
      )}
    </svg>
  );
}
