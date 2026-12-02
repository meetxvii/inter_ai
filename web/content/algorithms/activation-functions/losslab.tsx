"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors, pct } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { createRng } from "@/lib/engine/random";
import { usePalette } from "@/lib/viz/palette";

const sig = (z: number) => 1 / (1 + Math.exp(-z));
const PAIRS = ["sig-bce", "sig-mse", "tanh-mse", "lin-mse"] as const;
type Pair = (typeof PAIRS)[number];
const NAMES: Record<Pair, string> = { "sig-bce": "Sigmoid + BCE", "sig-mse": "Sigmoid + MSE", "tanh-mse": "Tanh + MSE", "lin-mse": "Linear + MSE" };

/** Loss and dLoss/dz for target y ∈ {0, 1} (tanh / linear use ±1 targets). */
function lossGrad(p: Pair, z: number, y: number): [number, number] {
  const t = 2 * y - 1;
  switch (p) {
    case "sig-bce": {
      const s = sig(z);
      const l = y === 1 ? Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
      return [l, s - y];
    }
    case "sig-mse": {
      const s = sig(z);
      return [(s - y) ** 2, 2 * (s - y) * s * (1 - s)];
    }
    case "tanh-mse": {
      const h = Math.tanh(z);
      return [(h - t) ** 2, 2 * (h - t) * (1 - h * h)];
    }
    case "lin-mse":
      return [(z - t) ** 2, 2 * (z - t)];
  }
}

/** 1-D data: class 1 for x > 0. Model z = w·x + b. */
function data() {
  const rng = createRng(12);
  return Array.from({ length: 80 }, (_, i) => {
    const y = i % 2;
    return { x: (y ? 1 : -1) * (0.3 + rng.next()), y };
  });
}

export function train(p: Pair, z0: number, lr: number, steps: number) {
  const pts = data();
  // start confidently wrong: positives get logit z0 < 0, negatives −z0
  let w = z0 / 0.8;
  let b = 0;
  const acc: { x: number; y: number }[] = [];
  let hit = NaN;
  for (let t = 0; t <= steps; t++) {
    const a = pts.filter((q) => (w * q.x + b > 0 ? 1 : 0) === q.y).length / pts.length;
    acc.push({ x: t, y: a });
    if (Number.isNaN(hit) && a >= 0.95) hit = t;
    let gw = 0;
    let gb = 0;
    for (const q of pts) {
      const g = lossGrad(p, w * q.x + b, q.y)[1];
      gw += (g * q.x) / pts.length;
      gb += g / pts.length;
    }
    w -= lr * gw;
    b -= lr * gb;
  }
  return { acc, hit, final: acc[acc.length - 1].y };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [z0, setZ0] = useState(-6);
  const [lr, setLr] = useState(0.5);
  const [sel, setSel] = useState<Pair>("sig-mse");
  const STEPS = 400;
  const runs = useMemo(() => PAIRS.map((p) => train(p, z0, lr, STEPS)), [z0, lr]);
  const rows = PAIRS.map((p, i) => ({ id: p, label: NAMES[p], color: colors[i] }));

  return (
    <LabFrame title="Output activation × loss" subtitle="How much gradient reaches the logit z for a positive example, and what that does to training a single unit with plain gradient descent from a confidently wrong start.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Start logit z₀ =" value={z0} min={-8} max={-0.5} step={0.5} onChange={setZ0} format={(v) => v.toFixed(1)} />
            <Slider label="Learning rate η =" value={lr} min={0.05} max={2} step={0.05} onChange={setLr} format={(v) => v.toFixed(2)} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Pair)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">|∂L/∂z| for a positive example (y = 1)</h4>
            <FunctionPlot
              points={[{ x: z0, y: Math.abs(lossGrad(sel, z0, 1)[1]) }]}
              extent={[-8, 4, -0.1, 2.2]}
              curves={PAIRS.map((p, i) => ({ f: (z: number) => Math.abs(lossGrad(p, z, 1)[1]), color: colors[i], width: p === sel ? 3.25 : 1.5 }))}
              label="Gradient magnitude at the logit for each pairing"
            />
            <Note>Left = confidently wrong. Dot: the highlighted pairing at the start logit. Linear + MSE keeps growing (off the top); sigmoid + BCE levels off at 1; the squashed MSE pairings fall to 0.</Note>
          </div>
          <div className="min-w-0">
            <h4 className="rail-heading">Training accuracy, plain gradient descent</h4>
            <XYPlot
              series={runs.map((r, i) => ({ id: PAIRS[i], data: r.acc, color: colors[i], width: PAIRS[i] === sel ? 2.75 : 1.4 }))}
              xRange={[0, STEPS]}
              yRange={[0, 1]}
              height={200}
              xLabel="step"
              yLabel="accuracy"
              label="Training accuracy per step for each pairing"
            />
            <Note>Every model starts with all 80 points wrong (accuracy 0). Same data, same learning rate, same start.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Pairing"
          rows={rows}
          cols={[
            { id: "g", label: "|∂L/∂z| at start", better: "none", fmt: (v) => v.toExponential(1) },
            { id: "hit", label: "Steps to 95%", better: "low", fmt: (v) => (Number.isFinite(v) ? v.toFixed(0) : `> ${STEPS}`) },
            { id: "acc", label: `Accuracy at ${STEPS}`, better: "high", fmt: pct },
          ]}
          values={runs.map((r, i) => [Math.abs(lossGrad(PAIRS[i], z0, 1)[1]), r.hit, r.final])}
          selected={sel}
          onSelect={(id) => setSel(id as Pair)}
        />
      </div>
    </LabFrame>
  );
}
