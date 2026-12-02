"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { createRng } from "@/lib/engine/random";
import { usePalette } from "@/lib/viz/palette";
import { softmax } from "./algo";

const MEANS = [1, 1.5, 2, 2.3, 0.5];
const BEST = Math.max(...MEANS);
const OBJ = ["reinforce", "baseline", "entropy", "ppo"] as const;
type Obj = (typeof OBJ)[number];
const NAMES: Record<Obj, string> = { reinforce: "REINFORCE", baseline: "REINFORCE + baseline", entropy: "+ baseline + entropy bonus", ppo: "PPO-clip (ε = 0.2)" };
const UPDATES = 200;
const BATCH = 8;
const SEEDS = 16;

const gradLog = (p: number[], a: number) => p.map((q, k) => (k === a ? 1 : 0) - q);

/** Average over seeds of expected reward, plus gradient variance at the uniform policy. */
export function runBandit(obj: Obj, offset: number, noise: number, lr: number) {
  const curve = new Array(UPDATES).fill(0);
  let finalEntropy = 0;
  for (let seed = 1; seed <= SEEDS; seed++) {
    const rng = createRng(seed * 7);
    let theta = MEANS.map(() => 0);
    let base = 0;
    for (let u = 0; u < UPDATES; u++) {
      const p = softmax(theta);
      const batch = Array.from({ length: BATCH }, () => {
        let r = rng.next();
        let a = 0;
        while (a < p.length - 1 && r > p[a]) r -= p[a++];
        return { a, R: MEANS[a] + offset + noise * rng.normal() };
      });
      const meanR = batch.reduce((s, x) => s + x.R, 0) / BATCH;
      const b = obj === "reinforce" ? 0 : base;
      if (obj === "ppo") {
        // several epochs on the clipped surrogate with the batch from π_old
        const pOld = p;
        let th = theta.slice();
        for (let ep = 0; ep < 4; ep++) {
          const pn = softmax(th);
          const g = th.map(() => 0);
          for (const { a, R } of batch) {
            const A = R - b;
            const ratio = pn[a] / pOld[a];
            const clipped = (A > 0 && ratio > 1.2) || (A < 0 && ratio < 0.8);
            if (clipped) continue;
            gradLog(pn, a).forEach((v, k) => (g[k] += (ratio * A * v) / BATCH));
          }
          th = th.map((v, k) => v + lr * g[k]);
        }
        theta = th;
      } else {
        const g = theta.map(() => 0);
        for (const { a, R } of batch) gradLog(p, a).forEach((v, k) => (g[k] += ((R - b) * v) / BATCH));
        if (obj === "entropy") {
          // ∇θ H(π) for a softmax: −p_k (log p_k + H)
          const H = -p.reduce((s, q) => s + q * Math.log(q), 0);
          p.forEach((q, k) => (g[k] += 0.05 * -q * (Math.log(q) + H)));
        }
        theta = theta.map((v, k) => v + lr * g[k]);
      }
      base = 0.9 * base + 0.1 * meanR;
      const pn = softmax(theta);
      curve[u] += pn.reduce((s, q, k) => s + q * MEANS[k], 0) / SEEDS;
      if (u === UPDATES - 1) finalEntropy += -pn.reduce((s, q) => s + (q > 0 ? q * Math.log(q) : 0), 0) / SEEDS;
    }
  }
  // per-sample gradient variance at the uniform policy (with a perfect baseline for the baseline methods)
  const rng = createRng(99);
  const p = MEANS.map(() => 1 / MEANS.length);
  const meanAll = MEANS.reduce((s, m) => s + m, 0) / MEANS.length + offset;
  const gs: number[][] = [];
  for (let i = 0; i < 2000; i++) {
    const a = rng.int(MEANS.length);
    const R = MEANS[a] + offset + noise * rng.normal();
    gs.push(gradLog(p, a).map((v) => (R - (obj === "reinforce" ? 0 : meanAll)) * v));
  }
  const mean = gs[0].map((_, k) => gs.reduce((s, g) => s + g[k], 0) / gs.length);
  const variance = gs.reduce((s, g) => s + g.reduce((t, v, k) => t + (v - mean[k]) ** 2, 0), 0) / gs.length;
  const regret = curve.reduce((s, v) => s + (BEST - v), 0);
  return { curve, finalEntropy, variance, regret };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [offset, setOffset] = useState(5);
  const [noise, setNoise] = useState(1);
  const [lr, setLr] = useState(0.1);
  const [eps, setEps] = useState(0.2);
  const [sel, setSel] = useState<Obj>("reinforce");
  const runs = useMemo(() => OBJ.map((o) => runBandit(o, offset, noise, lr)), [offset, noise, lr]);
  const rows = OBJ.map((o, i) => ({ id: o, label: NAMES[o], color: colors[i] }));

  return (
    <LabFrame title="Four policy-gradient objectives on one bandit" subtitle="A softmax policy over 5 slot machines (mean payouts 1, 1.5, 2, 2.3, 0.5), updated from batches of 8 pulls. Curves average 16 seeds.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Reward offset +" value={offset} min={0} max={10} step={0.5} onChange={setOffset} format={(v) => v.toFixed(1)} />
            <Slider label="Reward noise σ =" value={noise} min={0} max={3} step={0.25} onChange={setNoise} format={(v) => v.toFixed(2)} />
            <Slider label="Learning rate =" value={lr} min={0.02} max={0.4} step={0.02} onChange={setLr} format={(v) => v.toFixed(2)} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Obj)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Expected payout of the policy</h4>
            <XYPlot
              series={runs.map((r, i) => ({ id: OBJ[i], data: r.curve.map((v, u) => ({ x: u + 1, y: v })), color: colors[i], width: OBJ[i] === sel ? 2.75 : 1.3 }))}
              hlines={[{ y: BEST, color: palette.ink }]}
              xRange={[1, UPDATES]}
              yRange={[0.5, 2.4]}
              height={210}
              xLabel="update"
              yLabel="E[payout]"
              label="Expected payout of the policy per update for each objective; dashed line = best arm"
            />
            <Note>Adding a constant to every reward changes nothing about which arm is best, but plain REINFORCE&rsquo;s gradient scales with it, so its variance explodes. A baseline subtracts it back out.</Note>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">PPO&rsquo;s clipped objective vs ratio r = π/π_old</h4>
            <Slider label="Clip ε =" value={eps} min={0.05} max={0.5} step={0.05} onChange={setEps} format={(v) => v.toFixed(2)} />
            <FunctionPlot
              points={[]}
              extent={[0, 2, -1.8, 1.8]}
              curves={[
                { f: (r: number) => Math.min(r, Math.min(Math.max(r, 1 - eps), 1 + eps)), color: colors[3], width: 2.75 },
                { f: (r: number) => Math.min(-r, -Math.min(Math.max(r, 1 - eps), 1 + eps)), color: colors[3], width: 1.5 },
                { f: (r: number) => r, color: palette.inkFaint, width: 1, dash: "4 3" },
              ]}
              label="Clipped surrogate for advantage +1 (thick) and −1 (thin); dashed = unclipped r times A"
            />
            <Note>Thick: advantage A = +1, flat once r &gt; 1 + ε, so no incentive to push further. Thin: A = −1, flat once r &lt; 1 − ε. Dashed: the unclipped objective rA.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Objective"
          rows={rows}
          cols={[
            { id: "final", label: "Final payout", better: "high", fmt: (v) => v.toFixed(3) },
            { id: "regret", label: "Total regret", better: "low", fmt: (v) => v.toFixed(0), title: "Σ over updates of (best arm − expected payout)" },
            { id: "var", label: "Gradient variance", better: "low", fmt: (v) => v.toExponential(1), title: "Per-sample gradient variance at the uniform policy" },
            { id: "ent", label: "Final entropy", better: "none", fmt: (v) => v.toFixed(2), title: "Policy entropy in nats (max ln 5 = 1.61)" },
          ]}
          values={runs.map((r) => [r.curve[UPDATES - 1], r.regret, r.variance, r.finalEntropy])}
          selected={sel}
          onSelect={(id) => setSel(id as Obj)}
        />
      </div>
    </LabFrame>
  );
}
