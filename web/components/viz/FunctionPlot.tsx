"use client";

import { useHydrated } from "@/lib/viz/useHydrated";
import type { Extent } from "./PlaneView";

export interface Curve {
  f: (x: number) => number;
  color: string;
  width?: number;
  dash?: string;
}

interface Props {
  points: { x: number; y: number }[];
  curves: Curve[];
  /** Draw vertical residual segments from each point to this function. */
  residualsTo?: (x: number) => number;
  extent?: Extent;
  label: string;
  /** Optional piecewise segments, e.g. a regression tree's leaves. */
  steps?: { x0: number; x1: number; y: number; color: string }[];
}

/** 1-D regression view: data points, model curves, residuals in the gradient colour. */
export function FunctionPlot({ points, curves, residualsTo, extent = [-1.1, 1.1, -1.5, 1.5], steps = [], label }: Props) {
  // Data-dependent SVG renders after hydration only (see useHydrated).
  const hydrated = useHydrated();
  const W = 420;
  const H = 300;
  const [x0, x1, y0, y1] = extent;
  const sx = (x: number) => ((x - x0) / (x1 - x0)) * W;
  const sy = (y: number) => ((y1 - Math.max(y0 - 1, Math.min(y1 + 1, y))) / (y1 - y0)) * H;
  const path = (f: (x: number) => number) => {
    const n = 160;
    let d = "";
    for (let i = 0; i <= n; i++) {
      const x = x0 + (i / n) * (x1 - x0);
      d += `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(f(x)).toFixed(1)}`;
    }
    return d;
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full rounded-[4px] border border-rule bg-raised" role="img" aria-label={label}>
      <line x1={sx(x0)} x2={sx(x1)} y1={sy(0)} y2={sy(0)} stroke="var(--rule)" />
      <line x1={sx(0)} x2={sx(0)} y1={0} y2={H} stroke="var(--rule)" />
      {hydrated && residualsTo &&
        points.map((p, i) => (
          <line key={`r${i}`} x1={sx(p.x)} x2={sx(p.x)} y1={sy(p.y)} y2={sy(residualsTo(p.x))} stroke="var(--bwd)" strokeWidth={1.25} strokeOpacity={0.8} />
        ))}
      {hydrated && steps.map((s, i) => (
        <line key={`s${i}`} x1={sx(s.x0)} x2={sx(s.x1)} y1={sy(s.y)} y2={sy(s.y)} stroke={s.color} strokeWidth={2} strokeOpacity={0.8} />
      ))}
      {hydrated && curves.map((c, i) => (
        <path key={`c${i}`} d={path(c.f)} fill="none" stroke={c.color} strokeWidth={c.width ?? 2.25} strokeDasharray={c.dash} />
      ))}
      {hydrated && points.map((p, i) => (
        <circle key={`p${i}`} cx={sx(p.x)} cy={sy(p.y)} r={3.6} fill="var(--ink)" stroke="var(--paper-raised)" strokeWidth={1.25} />
      ))}
    </svg>
  );
}
