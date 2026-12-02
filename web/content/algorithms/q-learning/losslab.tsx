"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { createRng } from "@/lib/engine/random";
import { LAYOUTS, isTerminal, isWall, makeGrid, reward, sample, startState, transitions, type Grid } from "@/lib/rl/gridworld";
import { usePalette } from "@/lib/viz/palette";
import { argmax } from "./algo";

const TD = ["squared", "huber", "absolute", "clipreward"] as const;
type TdLoss = (typeof TD)[number];
const NAMES: Record<TdLoss, string> = { squared: "Squared TD (standard)", huber: "Huber TD (κ = 1)", absolute: "Absolute TD", clipreward: "Squared + reward clipping" };
const GAMMA = 0.9;
const SLIP = 0.1;
const EPISODES = 400;
const SEEDS = 4;

/** Step size applied to the TD error δ: the derivative of each TD loss. */
const tdStep = (l: TdLoss, d: number) => (l === "huber" ? Math.max(-1, Math.min(1, d)) : l === "absolute" ? Math.sign(d) * 0.5 : d);

function qStar(g: Grid): number[][] {
  let Q = g.cells.map(() => [0, 0, 0, 0]);
  for (let k = 0; k < 2000; k++) {
    Q = g.cells.map((_, s) =>
      isWall(g, s) || isTerminal(g, s)
        ? [0, 0, 0, 0]
        : [0, 1, 2, 3].map((a) => transitions(g, s, a, SLIP).reduce((acc, [p, n]) => acc + p * (reward(g, n) + (isTerminal(g, n) ? 0 : GAMMA * Math.max(...Q[n]))), 0)),
    );
  }
  return Q;
}

function policyValueAtStart(g: Grid, Q: number[][], Qs: number[][]): number {
  // value of the greedy policy of Q, evaluated exactly with the model
  const pi = Q.map((q) => argmax(q));
  let V = g.cells.map(() => 0);
  for (let k = 0; k < 1000; k++) V = g.cells.map((_, s) => (isWall(g, s) || isTerminal(g, s) ? 0 : transitions(g, s, pi[s], SLIP).reduce((acc, [p, n]) => acc + p * (reward(g, n) + (isTerminal(g, n) ? 0 : GAMMA * V[n])), 0)));
  const s0 = startState(g);
  return Math.max(...Qs[s0]) - V[s0];
}

export function runTd(layout: string, loss: TdLoss, noiseP: number, noiseSize: number, alpha: number) {
  const g = makeGrid(layout as keyof typeof LAYOUTS);
  const Qs = qStar(g);
  const states = g.cells.map((_, i) => i).filter((i) => !isWall(g, i) && !isTerminal(g, i));
  const errCurve = new Array(EPISODES).fill(0);
  let finalErr = 0;
  let regret = 0;
  for (let seed = 1; seed <= SEEDS; seed++) {
    const rng = createRng(100 + seed);
    const Q = g.cells.map(() => [0, 0, 0, 0]);
    for (let ep = 0; ep < EPISODES; ep++) {
      let s = startState(g);
      for (let t = 0; t < 100; t++) {
        const a = rng.next() < 0.2 ? rng.int(4) : argmax(Q[s]);
        const s2 = sample(g, s, a, SLIP, rng);
        let r = reward(g, s2) + (rng.next() < noiseP ? (rng.next() < 0.5 ? -1 : 1) * noiseSize : 0);
        if (loss === "clipreward") r = Math.max(-1, Math.min(1, r));
        const term = isTerminal(g, s2);
        const d = r + (term ? 0 : GAMMA * Math.max(...Q[s2])) - Q[s][a];
        Q[s][a] += alpha * tdStep(loss, d);
        if (term) break;
        s = s2;
      }
      const rmse = Math.sqrt(states.reduce((acc, i) => acc + Q[i].reduce((b, v, a) => b + (v - Qs[i][a]) ** 2, 0), 0) / (states.length * 4));
      errCurve[ep] += rmse / SEEDS;
    }
    regret += policyValueAtStart(g, Q, Qs) / SEEDS;
  }
  finalErr = errCurve.slice(-50).reduce((a, b) => a + b, 0) / 50;
  return { errCurve, finalErr, regret };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [layout, setLayout] = useState("classic");
  const [noiseP, setNoiseP] = useState(0.1);
  const [noiseSize, setNoiseSize] = useState(10);
  const [alpha, setAlpha] = useState(0.1);
  const [sel, setSel] = useState<TdLoss>("squared");
  const runs = useMemo(() => TD.map((l) => runTd(layout, l, noiseP, noiseSize, alpha)), [layout, noiseP, noiseSize, alpha]);
  const rows = TD.map((l, i) => ({ id: l, label: NAMES[l], color: colors[i] }));

  return (
    <LabFrame title="Same Q-learner, four TD losses" subtitle="Tabular Q-learning (ε = 0.2, γ = 0.9, slip 0.1) with occasional large, zero-mean reward noise. Q* is computed exactly from the model; results average 4 seeds.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Layout" value={layout} options={Object.keys(LAYOUTS)} onChange={setLayout} format={(l) => LAYOUTS[l].name} />
            <Slider label="Noise probability" value={noiseP} min={0} max={0.3} step={0.05} onChange={setNoiseP} format={(v) => `${Math.round(v * 100)}%`} />
            <Slider label="Noise size ±" value={noiseSize} min={1} max={20} step={1} onChange={setNoiseSize} />
            <Slider label="Step size α =" value={alpha} min={0.02} max={0.5} step={0.02} onChange={setAlpha} format={(v) => v.toFixed(2)} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as TdLoss)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">RMSE between Q and Q* per episode</h4>
            <XYPlot
              series={runs.map((r, i) => ({ id: TD[i], data: r.errCurve.map((v, e) => ({ x: e + 1, y: v })), color: colors[i], width: TD[i] === sel ? 2.75 : 1.3 }))}
              xRange={[1, EPISODES]}
              yRange={[0, Math.min(3, Math.max(0.5, ...runs.map((r) => Math.max(...r.errCurve.slice(20)))))]}
              height={210}
              xLabel="episode"
              yLabel="RMSE(Q, Q*)"
              label="Error of the learned Q-values against the exact Q* over training, for each TD loss"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">What changes</h4>
            <Note>
              The tabular update Q ← Q + α·δ is a gradient step on ½δ². Huber clips how far one surprising reward can move a value; the absolute loss moves by a fixed amount, tracking a median instead of a mean; reward clipping changes the rewards themselves, so it can change what is optimal.
            </Note>
          </div>
        </div>
        <LossMatrix
          rows={rows}
          cols={[
            { id: "err", label: "Final RMSE(Q, Q*)", better: "low", title: "Averaged over the last 50 episodes and 4 seeds" },
            { id: "reg", label: "Greedy-policy regret at start", better: "low", fmt: (v) => (Math.abs(v) < 1e-9 ? "0" : v.toFixed(3)), title: "V*(start) − V^π(start) for the greedy policy, exact" },
          ]}
          values={runs.map((r) => [r.finalErr, r.regret])}
          selected={sel}
          onSelect={(id) => setSel(id as TdLoss)}
        />
      </div>
    </LabFrame>
  );
}
