"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { createRng } from "@/lib/engine/random";
import { INITS, deepStats, initStd, type DeepAct, type Init } from "@/lib/ml/deepstats";
import { usePalette } from "@/lib/viz/palette";

const KEYS = Object.keys(INITS) as Init[];
const K = 10;
const WIDTH = 32;
const BATCH = 128;
const MAX_DEPTH = 20;
const big = (v: number) => (v >= 1000 ? v.toExponential(1) : v.toFixed(3));

/** Forward a random batch to MAX_DEPTH, reading the initial cross-entropy (random labels) after every layer. */
export function lossByDepth(init: Init, act: DeepAct) {
  const rng = createRng(5);
  const sd = initStd(init, WIDTH);
  const Wout = Array.from({ length: K * WIDTH }, () => rng.normal() * initStd(init, WIDTH));
  const labels = Array.from({ length: BATCH }, () => rng.int(K));
  let H = Array.from({ length: BATCH }, () => Array.from({ length: WIDTH }, () => rng.normal()));
  const out: { x: number; y: number }[] = [];
  for (let l = 1; l <= MAX_DEPTH; l++) {
    const W = Array.from({ length: WIDTH * WIDTH }, () => rng.normal() * sd);
    H = H.map((h) => {
      const z = new Array(WIDTH).fill(0);
      for (let i = 0; i < WIDTH; i++) for (let j = 0; j < WIDTH; j++) z[i] += W[i * WIDTH + j] * h[j];
      return z.map((v) => (act === "relu" ? Math.max(0, v) : act === "tanh" ? Math.tanh(v) : v));
    });
    let ce = 0;
    H.forEach((h, b) => {
      const z = Array.from({ length: K }, (_, k) => h.reduce((s, v, j) => s + Wout[k * WIDTH + j] * v, 0));
      // exact log-sum-exp: clipping p would cap the loss near 16 nats and hide how bad huge logits are
      const m = Math.max(...z);
      ce += m + Math.log(z.reduce((acc, v) => acc + Math.exp(v - m), 0)) - z[labels[b]];
    });
    out.push({ x: l, y: ce / BATCH });
  }
  return out;
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [act, setAct] = useState<DeepAct>("relu");
  const [depth, setDepth] = useState(10);
  const [sel, setSel] = useState<Init>("he");
  const curves = useMemo(() => KEYS.map((k) => lossByDepth(k, act)), [act]);
  const stats = useMemo(() => KEYS.map((k) => deepStats({ depth, width: WIDTH, batch: 64, act, init: k, batchNorm: false })), [depth, act]);
  const logK = Math.log(K);
  const rows = KEYS.map((k, i) => ({ id: k, label: INITS[k], color: colors[i] }));

  return (
    <LabFrame title="Where each init starts you on the loss" subtitle="A random deep MLP (width 32) on random inputs with 10 random labels: the cross-entropy before any training, and the signal statistics behind it.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Activation" value={act} options={["relu", "tanh"] as DeepAct[]} onChange={setAct} format={(a) => (a === "relu" ? "ReLU" : "tanh")} />
            <Slider label="Depth" value={depth} min={1} max={MAX_DEPTH} step={1} onChange={setDepth} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Init)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Initial cross-entropy vs depth (log scale)</h4>
            <XYPlot
              series={curves.map((c, i) => ({ id: KEYS[i], data: c.map((p) => ({ x: p.x, y: Math.log10(p.y) })), color: colors[i], width: KEYS[i] === sel ? 2.75 : 1.4 }))}
              hlines={[{ y: Math.log10(logK), color: palette.ink }]}
              points={[{ x: depth, y: Math.log10(curves[KEYS.indexOf(sel)][depth - 1].y), color: colors[KEYS.indexOf(sel)] }]}
              xRange={[1, MAX_DEPTH]}
              yRange={[0, 13]}
              height={220}
              xLabel="depth"
              yLabel="log₁₀ initial loss"
              label="Initial loss against depth for each init; dashed line = log K"
            />
            <Note>Dashed line: log K = {logK.toFixed(2)}, the loss of a uniform guess. Curves above it start out confidently wrong.</Note>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Why it matters</h4>
            <Note>
              A huge initial loss means huge logits, hence saturated softmax and exploding gradients. A loss of exactly log K can still hide a dead network: too-small weights give tiny logits (the signal vanishes until every unit reads
              numerically the same), and zero weights make every unit identical.
            </Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Init"
          rows={rows}
          cols={[
            { id: "ce", label: "Initial CE", better: "none", fmt: big, title: `Compare with log K = ${logK.toFixed(2)}` },
            { id: "gap", label: "|CE − log K|", better: "low", fmt: big },
            { id: "std", label: "Last-layer act. std", better: "none", fmt: (v) => v.toExponential(1) },
            { id: "grad", label: "Grad ratio first/last", better: "none", fmt: (v) => (Number.isFinite(v) ? v.toExponential(1) : "–"), title: "Gradient norm at layer 1 divided by the last layer's" },
            { id: "uniq", label: "Distinct units", better: "high", fmt: (v) => v.toFixed(0) },
          ]}
          values={KEYS.map((k, i) => {
            const ce = curves[i][depth - 1].y;
            const st = stats[i];
            return [ce, Math.abs(ce - logK), st[depth - 1].std, st[0].gradNorm / st[depth - 1].gradNorm, WIDTH - st[depth - 1].identicalUnits];
          })}
          selected={sel}
          onSelect={(id) => setSel(id as Init)}
          caption={`At depth ${depth}`}
        />
      </div>
    </LabFrame>
  );
}
