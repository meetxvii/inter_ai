"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { LAYOUTS, isTerminal, isWall, makeGrid, startState, type Grid } from "@/lib/rl/gridworld";
import { usePalette } from "@/lib/viz/palette";
import { greedyPolicy, qValue } from "./algo";

const MAX_SWEEPS = 120;

function sweep(g: Grid, V: number[], slip: number, gamma: number): number[] {
  return g.cells.map((_, i) => {
    if (isWall(g, i) || isTerminal(g, i)) return 0;
    let best = -Infinity;
    for (let a = 0; a < 4; a++) best = Math.max(best, qValue(g, V, i, a, slip, gamma));
    return best;
  });
}

/** Exact value of a fixed policy by iterating its Bellman equation to convergence. */
function evaluate(g: Grid, pi: (number | null)[], slip: number, gamma: number): number[] {
  let V = g.cells.map(() => 0);
  for (let k = 0; k < 3000; k++) {
    const N = g.cells.map((_, i) => (pi[i] === null ? 0 : qValue(g, V, i, pi[i]!, slip, gamma)));
    const d = Math.max(...N.map((v, i) => Math.abs(v - V[i])));
    V = N;
    if (d < 1e-11) break;
  }
  return V;
}

const inf = (a: number[], b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

export function analyse(layout: string, gamma: number, slip: number) {
  const g = makeGrid(layout as keyof typeof LAYOUTS);
  let Vs = g.cells.map(() => 0);
  for (let k = 0; k < 5000; k++) {
    const N = sweep(g, Vs, slip, gamma);
    const d = inf(N, Vs);
    Vs = N;
    if (d < 1e-12) break;
  }
  const s0 = startState(g);
  let V = g.cells.map(() => 0);
  const rows: { k: number; residual: number; valueErr: number; regret: number; regretStart: number; policy: string }[] = [];
  for (let k = 1; k <= MAX_SWEEPS; k++) {
    const N = sweep(g, V, slip, gamma);
    const residual = inf(N, V);
    V = N;
    const pi = greedyPolicy(g, V, slip, gamma);
    const Vpi = evaluate(g, pi, slip, gamma);
    rows.push({ k, residual, valueErr: inf(V, Vs), regret: inf(Vs, Vpi) < 1e-8 ? 0 : inf(Vs, Vpi), regretStart: Vs[s0] - Vpi[s0], policy: pi.join(",") });
  }
  return rows;
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [layout, setLayout] = useState("classic");
  const [gamma, setGamma] = useState(0.9);
  const [slip, setSlip] = useState(0.2);
  const [eps, setEps] = useState(0.01);
  const rows = useMemo(() => analyse(layout, gamma, slip), [layout, gamma, slip]);
  const lg = (v: number) => Math.log10(Math.max(v, 1e-9));

  const stopAt = (pred: (i: number) => boolean) => {
    const i = rows.findIndex((_, j) => pred(j));
    return i < 0 ? rows.length - 1 : i;
  };
  const rules: [string, number][] = [
    [`Residual < ε (${eps})`, stopAt((i) => rows[i].residual < eps)],
    ["Residual < ε(1−γ)/2γ (guaranteed ε-optimal)", stopAt((i) => rows[i].residual < (eps * (1 - gamma)) / (2 * gamma))],
    ["Greedy policy unchanged for 3 sweeps", stopAt((i) => i >= 3 && rows[i].policy === rows[i - 1].policy && rows[i].policy === rows[i - 2].policy && rows[i].policy === rows[i - 3].policy)],
    ["Fixed budget: 10 sweeps", 9],
  ];

  return (
    <LabFrame title="Bellman residual, value error and policy loss" subtitle="Value iteration on the gridworld. The residual is what you can measure; the value error and the greedy policy's regret are what you care about (computed here exactly).">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Layout" value={layout} options={Object.keys(LAYOUTS)} onChange={setLayout} format={(l) => LAYOUTS[l].name} />
            <Slider label="Discount γ =" value={gamma} min={0.5} max={0.99} step={0.01} onChange={setGamma} format={(v) => v.toFixed(2)} />
            <Slider label="Slip =" value={slip} min={0} max={0.4} step={0.05} onChange={setSlip} format={(v) => v.toFixed(2)} />
            <Select label="Tolerance ε" value={eps} options={[0.1, 0.01, 0.001]} onChange={setEps} />
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">log₁₀ error vs sweep</h4>
            <XYPlot
              series={[
                { id: "res", data: rows.map((r) => ({ x: r.k, y: lg(r.residual) })), color: colors[0], width: 2.25 },
                { id: "val", data: rows.map((r) => ({ x: r.k, y: lg(r.valueErr) })), color: colors[1], width: 2.25 },
                { id: "reg", data: rows.map((r) => ({ x: r.k, y: lg(r.regret) })), color: colors[2], width: 2.25 },
              ]}
              points={rules.map(([, i], j) => ({ x: rows[i].k, y: lg(rows[i].residual), color: j === 1 ? palette.ink : palette.inkFaint, r: 3.5 }))}
              hlines={[{ y: lg(eps) }]}
              xRange={[1, MAX_SWEEPS]}
              yRange={[-9, 1]}
              height={220}
              xLabel="sweep"
              label="Bellman residual, value error and policy regret per sweep, log scale"
            />
            <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-ink-soft">
              <span style={{ color: colors[0] }}>━ Bellman residual ‖V<sub>k</sub> − V<sub>k−1</sub>‖∞</span>
              <span style={{ color: colors[1] }}>━ value error ‖V<sub>k</sub> − V*‖∞</span>
              <span style={{ color: colors[2] }}>━ policy regret ‖V* − V<sup>π<sub>k</sub></sup>‖∞</span>
            </p>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Reading it</h4>
            <Note>
              The residual and the value error fall at rate γ per sweep, so higher γ means slower convergence. The policy regret (the real loss of acting greedily) usually hits exactly 0 long before the values converge: the greedy policy is right before its values are.
              A regret curve that drops off the bottom of the chart has reached exactly 0.
            </Note>
            <Note>Guarantee: if the residual is below ε(1−γ)/(2γ), the greedy policy is within ε of optimal in every state.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Stopping rule"
          rows={rules.map(([l], i) => ({ id: String(i), label: l }))}
          cols={[
            { id: "k", label: "Sweeps", better: "low", fmt: (v) => v.toFixed(0) },
            { id: "res", label: "Residual", better: "none", fmt: (v) => v.toExponential(1) },
            { id: "val", label: "Value error", better: "low", fmt: (v) => v.toExponential(1) },
            { id: "reg", label: "Policy regret", better: "low", fmt: (v) => (v === 0 ? "0" : v.toExponential(1)) },
          ]}
          values={rules.map(([, i]) => [rows[i].k, rows[i].residual, rows[i].valueErr, rows[i].regret])}
          caption="Where each rule stops, and what it leaves behind"
        />
      </div>
    </LabFrame>
  );
}
