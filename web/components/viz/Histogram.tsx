"use client";

import { useHydrated } from "@/lib/viz/useHydrated";

interface Props {
  values: number[];
  range: [number, number];
  bins?: number;
  color?: string;
  height?: number;
  /** Optional second sample drawn as an outline (e.g. real vs generated). */
  compare?: number[];
  compareColor?: string;
  label: string;
}

/** Counts per bin, normalised to the tallest bar of either sample. */
export function Histogram({ values, range, bins = 30, color = "var(--fwd)", height = 80, compare, compareColor = "var(--bwd)", label }: Props) {
  const hydrated = useHydrated();
  const [lo, hi] = range;
  const count = (vs: number[]) => {
    const c = new Array(bins).fill(0);
    for (const v of vs) {
      const k = Math.floor(((v - lo) / (hi - lo)) * bins);
      if (k >= 0 && k < bins) c[k]++;
    }
    return c;
  };
  const a = count(values);
  const b = compare ? count(compare) : null;
  const maxA = Math.max(1, ...a);
  const maxB = b ? Math.max(1, ...b) : 1;
  const W = 300;
  const bw = W / bins;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="block w-full border-b border-rule" style={{ height }} role="img" aria-label={label}>
      {hydrated && a.map((c, k) => <rect key={k} x={k * bw + 0.5} y={height - (c / maxA) * (height - 2)} width={bw - 1} height={(c / maxA) * (height - 2)} fill={color} fillOpacity={0.7} />)}
      {hydrated && b && (
        <polyline
          points={b.map((c, k) => `${k * bw},${height - (c / maxB) * (height - 2)} ${(k + 1) * bw},${height - (c / maxB) * (height - 2)}`).join(" ")}
          fill="none"
          stroke={compareColor}
          strokeWidth={2}
          vectorEffect="non-scaling-stroke"
        />
      )}
    </svg>
  );
}
