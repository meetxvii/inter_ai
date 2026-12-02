"use client";

import { useMemo, useState } from "react";
import { Bars, LabFrame, LossMatrix, SeriesChips, lossColors, pct } from "@/components/losslab/common";
import { Note, Select, Toggle } from "@/components/viz/Controls";
import { createRng } from "@/lib/engine/random";
import { entropy, kl, softmax } from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";

const KEYS = 6;
const DIMS = [4, 16, 64, 256, 1024];
const AUX = ["ce", "kl", "mse", "entropy"] as const;
type Aux = (typeof AUX)[number];
const NAMES: Record<Aux, string> = { ce: "CE to gold key", kl: "KL(teacher ‖ attn)", mse: "MSE on weights", entropy: "Entropy penalty" };

/** Raw scores q·kⱼ for random unit-variance q, kⱼ in dimension d (same seed for every d). */
export function rawScores(d: number): number[] {
  const rng = createRng(11);
  const q = Array.from({ length: d }, () => rng.normal());
  return Array.from({ length: KEYS }, () => {
    let s = 0;
    for (let i = 0; i < d; i++) s += q[i] * rng.normal();
    return s;
  });
}

const teacher = (gold: number) => Array.from({ length: KEYS }, (_, j) => (j === gold ? 0.7 : 0.3 / (KEYS - 1)));

function auxLoss(id: Aux, s: number[], gold: number): number {
  const a = softmax(s);
  switch (id) {
    case "ce":
      return -Math.log(Math.max(a[gold], 1e-300));
    case "kl":
      return kl(teacher(gold), a);
    case "mse":
      return a.reduce((acc, v, j) => acc + (v - (j === gold ? 1 : 0)) ** 2, 0);
    case "entropy":
      return entropy(a);
  }
}

function gradScores(id: Aux, s: number[], gold: number): number[] {
  const h = 1e-5;
  return s.map((_, j) => {
    const up = s.slice();
    const dn = s.slice();
    up[j] += h;
    dn[j] -= h;
    return (auxLoss(id, up, gold) - auxLoss(id, dn, gold)) / (2 * h);
  });
}

/** Frobenius norm of the softmax Jacobian diag(a) − aaᵀ: how much gradient can flow back into the scores. */
export function jacobianNorm(a: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) for (let j = 0; j < a.length; j++) s += ((i === j ? a[i] : 0) - a[i] * a[j]) ** 2;
  return Math.sqrt(s);
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [d, setD] = useState(256);
  const [scaled, setScaled] = useState(false);
  const [gold, setGold] = useState(2);
  const [sel, setSel] = useState<Aux>("mse");
  const scores = useMemo(() => rawScores(d).map((v) => (scaled ? v / Math.sqrt(d) : v)), [d, scaled]);
  const a = softmax(scores);
  const g = gradScores(sel, scores, gold);
  const H = entropy(a);
  const table = DIMS.map((dd) => {
    const raw = rawScores(dd);
    const au = softmax(raw);
    const as = softmax(raw.map((v) => v / Math.sqrt(dd)));
    return [Math.max(...au), jacobianNorm(au), Math.max(...as), jacobianNorm(as)];
  });

  return (
    <LabFrame title="Losses and metrics on the attention weights" subtitle="One query attending over 6 keys with random unit-variance entries in dimension d. Watch the softmax saturate without the 1/√d scale, then compare auxiliary losses that supervise where attention should go.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Key/query dimension d" value={d} options={DIMS} onChange={setD} />
            <Toggle label="Scale scores by 1/√d" checked={scaled} onChange={setScaled} />
            <Select label="Gold key (supervision)" value={gold} options={[0, 1, 2, 3, 4, 5]} onChange={setGold} format={(k) => `key ${k + 1}`} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={AUX.map((x, i) => ({ id: x, label: NAMES[x], color: colors[i] }))} selected={sel} onSelect={(id) => setSel(id as Aux)} />
            </div>
          </fieldset>
          <div className="flex min-w-0 flex-col gap-4">
            <div>
              <h4 className="rail-heading">Attention weights softmax(scores)</h4>
              <Bars label="Attention weight per key" max={1} items={a.map((v, j) => ({ label: `key ${j + 1}`, value: v, color: j === gold ? palette.fwd : palette.inkFaint, strong: j === gold }))} />
              <p className="mt-1 text-xs text-ink-faint">Blue = the gold key used by the supervised losses.</p>
            </div>
            <dl className="grid grid-cols-3 gap-3 text-sm">
              <div>
                <dt className="text-xs text-ink-faint">Entropy</dt>
                <dd className="font-semibold">{H.toFixed(3)} nats</dd>
              </div>
              <div>
                <dt className="text-xs text-ink-faint">Effective keys e^H</dt>
                <dd className="font-semibold">{Math.exp(H).toFixed(2)}</dd>
              </div>
              <div>
                <dt className="text-xs text-ink-faint">Jacobian norm</dt>
                <dd className="font-semibold">{jacobianNorm(a).toExponential(1)}</dd>
              </div>
            </dl>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Gradient of {NAMES[sel]} w.r.t. each score</h4>
            <Bars label="dLoss/dscore" max={Math.max(0.05, ...g.map(Math.abs))} fmt={(v) => (v >= 0 ? "+" : "") + v.toExponential(1)} items={g.map((v, j) => ({ label: `key ${j + 1}`, value: v, color: palette.bwd, strong: j === gold }))} />
            <LossMatrix
              rowHeader="Auxiliary loss"
              rows={AUX.map((x, i) => ({ id: x, label: NAMES[x], color: colors[i] }))}
              cols={[
                { id: "v", label: "Value", better: "none" },
                { id: "g", label: "‖∇ scores‖", better: "none", fmt: (v) => v.toExponential(1) },
              ]}
              values={AUX.map((x) => [auxLoss(x, scores, gold), Math.hypot(...gradScores(x, scores, gold))])}
              selected={sel}
              onSelect={(id) => setSel(id as Aux)}
            />
          </div>
        </div>
        <LossMatrix
          rowHeader="Dimension d"
          rows={DIMS.map((dd) => ({ id: String(dd), label: `d = ${dd}` }))}
          cols={[
            { id: "um", label: "Unscaled: max weight", better: "none", fmt: pct },
            { id: "uj", label: "Unscaled: Jacobian norm", better: "none", fmt: (v) => v.toExponential(1) },
            { id: "sm", label: "Scaled: max weight", better: "none", fmt: pct },
            { id: "sj", label: "Scaled: Jacobian norm", better: "none", fmt: (v) => v.toExponential(1) },
          ]}
          values={table}
          selected={String(d)}
          onSelect={(id) => setD(Number(id))}
          caption="Score variance grows like d, so without 1/√d the softmax becomes one-hot and passes almost no gradient back"
        />
        <Note>
          The Jacobian norm measures how much any loss gradient can reach the scores through the softmax. Cross-entropy to the gold key keeps a large gradient even through a saturated softmax when the wrong key wins, because the log undoes the exponent. MSE on the weights does not.
        </Note>
      </div>
    </LabFrame>
  );
}
