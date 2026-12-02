"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { PlaneView } from "@/components/viz/PlaneView";
import { usePalette } from "@/lib/viz/palette";
import { OPT_KEYS, OPTIMIZERS, SURFACES as BASE, update, type Opt } from "./algo";

type Ext = [number, number, number, number];
interface Surf {
  name: string;
  extent: Ext;
  start: readonly [number, number];
  lr: number;
  fStar: number;
  f: (x: number, y: number) => number;
  g: (x: number, y: number) => number[];
}

// separable 2-point logistic problem: (1, 0.5) → +1, (−1, −0.3) → −1
const LX = [
  [1, 0.5, 1],
  [-1, -0.3, -1],
];
const sp = (z: number) => (z > 30 ? z : Math.log1p(Math.exp(z)));
const sg = (z: number) => 1 / (1 + Math.exp(-z));

export const SURFACES: Record<string, Surf> = {
  ravine: { ...BASE.ravine, lr: 0.3, fStar: 0 },
  rosenbrock: { ...BASE.rosenbrock, lr: 0.015, fStar: 0 },
  saddle: { ...BASE.saddle, lr: 0.1, fStar: -1 },
  kink: { name: "Kinked (L1)", extent: [-3, 3, -2, 2], start: [-2.5, 1.5], lr: 0.1, fStar: 0, f: (x, y) => Math.abs(x) + 2 * Math.abs(y), g: (x, y) => [Math.sign(x), 2 * Math.sign(y)] },
  logistic: {
    name: "Logistic, separable",
    extent: [-2, 6, -3, 5],
    start: [-1.5, 2.5],
    lr: 0.5,
    fStar: 0,
    f: (a, b) => LX.reduce((s, [x, y, l]) => s + sp(-l * (a * x + b * y)), 0) / 2,
    g: (a, b) => LX.reduce((acc, [x, y, l]) => {
      const c = -l * sg(-l * (a * x + b * y)) / 2;
      return [acc[0] + c * x, acc[1] + c * y];
    }, [0, 0]),
  },
};
const KEYS = Object.keys(SURFACES);
const STEPS = 300;
const TOL = 1e-3;

export function run(s: Surf, o: Opt, lrMul: number) {
  let r = { p: [...s.start] as [number, number], m: [0, 0] as [number, number], v: [0, 0] as [number, number] };
  const path = [{ x: r.p[0], y: r.p[1] }];
  const losses = [s.f(r.p[0], r.p[1]) - s.fStar];
  let diverged = false;
  for (let t = 1; t <= STEPS; t++) {
    const g = s.g(r.p[0], r.p[1]) as [number, number];
    r = { ...r, ...update(o, r as never, g, s.lr * lrMul, t, s.g) };
    const gap = s.f(r.p[0], r.p[1]) - s.fStar;
    if (!Number.isFinite(gap) || Math.hypot(...r.p) > 1e3) {
      diverged = true;
      break;
    }
    path.push({ x: r.p[0], y: r.p[1] });
    losses.push(gap);
  }
  // settled = first step after which the gap stays below the tolerance for good
  let last = losses.length - 1;
  while (last >= 0 && losses[last] < TOL) last--;
  const settled = diverged ? Infinity : last === losses.length - 1 ? NaN : last + 1;
  return { path, losses, settled, final: losses[losses.length - 1] };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [surface, setSurface] = useState("ravine");
  const [lrMul, setLrMul] = useState(1);
  const [hl, setHl] = useState<Opt>("adam");

  const all = useMemo(() => Object.fromEntries(KEYS.map((k) => [k, OPT_KEYS.map((o) => run(SURFACES[k], o, lrMul))])), [lrMul]);
  const S = SURFACES[surface];
  const runs = all[surface];
  const [x0, x1, y0, y1] = S.extent;
  const levels = useMemo(() => {
    const vals: number[] = [];
    for (let i = 0; i <= 20; i++) for (let j = 0; j <= 20; j++) vals.push(S.f(x0 + ((x1 - x0) * i) / 20, y0 + ((y1 - y0) * j) / 20));
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    return Array.from({ length: 9 }, (_, i) => lo + (hi - lo) * ((i + 1) / 10) ** 2);
  }, [S, x0, x1, y0, y1]);

  return (
    <LabFrame title="Same optimizers, different loss landscapes" subtitle="Five optimizers from the same start on each surface (each with its own base learning rate), for 300 steps.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="flex flex-col gap-3">
            <legend className="sr-only">Settings</legend>
            <span className="field-label">Loss surface</span>
            <SeriesChips items={KEYS.map((k) => ({ id: k, label: SURFACES[k].name, color: palette.inkFaint }))} selected={surface} onSelect={setSurface} label="Loss surface" />
            <Slider label="Learning rate ×" value={lrMul} min={0.25} max={3} step={0.25} onChange={setLrMul} format={(v) => v.toFixed(2)} />
          </fieldset>
          <div className="min-w-0">
            <PlaneView
              extent={S.extent}
              aspect={(y1 - y0) / (x1 - x0)}
              contours={levels.map((l) => ({ f: S.f, level: l, color: palette.rule, width: 1 }))}
              overlay={runs.map((r, i) => (
                <polyline
                  key={OPT_KEYS[i]}
                  points={r.path.map((p) => `${p.x},${p.y}`).join(" ")}
                  fill="none"
                  stroke={colors[i]}
                  strokeWidth={OPT_KEYS[i] === hl ? 2.75 : 1.25}
                  strokeOpacity={OPT_KEYS[i] === hl ? 1 : 0.75}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              points={[{ x: S.start[0], y: S.start[1], color: palette.ink, r: 4 }]}
              label={`Optimizer paths on ${S.name}`}
            />
            <div className="mt-3">
              <SeriesChips items={OPT_KEYS.map((o, i) => ({ id: o, label: OPTIMIZERS[o], color: colors[i] }))} selected={hl} onSelect={(id) => setHl(id as Opt)} />
            </div>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">log₁₀ (loss − optimum) vs step</h4>
            <XYPlot
              series={runs.map((r, i) => ({ id: OPT_KEYS[i], data: r.losses.map((l, t) => ({ x: t, y: Math.log10(Math.max(1e-8, l)) })), color: colors[i], width: OPT_KEYS[i] === hl ? 2.5 : 1.25 }))}
              hlines={[{ y: Math.log10(TOL) }]}
              xRange={[0, STEPS]}
              yRange={[-8, 2]}
              height={200}
              xLabel="step"
              label="Loss gap on a log scale; dashed line = tolerance"
            />
            <Note>Dashed line: tolerance 10⁻³ above the optimum. A curve that flattens or bounces above it never &ldquo;converges&rdquo; by this test.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Loss surface"
          rows={KEYS.map((k) => ({ id: k, label: SURFACES[k].name }))}
          cols={OPT_KEYS.map((o) => ({ id: o, label: OPTIMIZERS[o], better: "low" as const, fmt: (v: number) => (v === Infinity ? "diverged" : Number.isFinite(v) ? v.toFixed(0) : "never") }))}
          values={KEYS.map((k) => all[k].map((r) => r.settled))}
          selected={surface}
          onSelect={setSurface}
          bestBy="row"
          caption="Steps until the loss stays within 10⁻³ of the optimum (never = not within 300 steps); fastest per surface underlined"
        />
      </div>
    </LabFrame>
  );
}
