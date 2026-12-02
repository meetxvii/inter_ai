"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, lossColors, pct } from "@/components/losslab/common";
import { Note, Slider, Toggle } from "@/components/viz/Controls";
import { usePalette } from "@/lib/viz/palette";

const TRAIN = "the cat sat on the mat. the dog sat on the log. the cat saw the dog. the dog saw the cat on the mat. a cat and a dog sat. ".repeat(2);
const TEST = "the dog sat on the mat.";
const ALPHA = [...new Set(TRAIN)].sort();
const V = ALPHA.length;
const CONTEXTS = [0, 1, 2, 3, 4];
const PAD_TO = 48;

/** Character n-gram with add-α smoothing: stands in for an RNN whose hidden state remembers the last c characters. */
export function charModel(c: number, alpha: number) {
  const counts = new Map<string, Map<string, number>>();
  for (let i = 0; i < TRAIN.length; i++) {
    for (let k = 0; k <= c; k++) {
      if (i - k < 0) break;
      const ctx = TRAIN.slice(i - k, i);
      const m = counts.get(ctx) ?? new Map<string, number>();
      m.set(TRAIN[i], (m.get(TRAIN[i]) ?? 0) + 1);
      counts.set(ctx, m);
    }
  }
  return (ctx: string): number[] => {
    const m = counts.get(ctx.slice(Math.max(0, ctx.length - c))) ?? new Map<string, number>();
    const total = [...m.values()].reduce((a, b) => a + b, 0);
    return ALPHA.map((ch) => ((m.get(ch) ?? 0) + alpha) / (total + alpha * V));
  };
}

export function perStep(c: number, alpha: number) {
  const model = charModel(c, alpha);
  return Array.from({ length: TEST.length - 1 }, (_, t) => {
    const p = model(TEST.slice(0, t + 1));
    const target = TEST[t + 1];
    const k = ALPHA.indexOf(target);
    const arg = p.indexOf(Math.max(...p));
    const smoothCE = -p.reduce((s, v, j) => s + ((j === k ? 0.9 : 0) + 0.1 / V) * Math.log(v), 0);
    return { target, nll: -Math.log(p[k]), correct: arg === k, smoothCE };
  });
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [ctx, setCtx] = useState(2);
  const [alpha, setAlpha] = useState(0.1);
  const [pad, setPad] = useState(false);
  const steps = useMemo(() => CONTEXTS.map((c) => perStep(c, alpha)), [alpha]);
  const cur = steps[ctx];
  const T = cur.length;
  const sum = cur.reduce((s, x) => s + x.nll, 0);
  const nPad = PAD_TO - T;
  const padNll = -Math.log(0.99);
  const maxBits = Math.max(...cur.map((s) => s.nll / Math.LN2), 1);
  const variants: [string, number, boolean][] = [
    ["Masked mean (real tokens only)", sum / T, true],
    [pad ? `Mean incl. ${nPad} pad tokens` : "Mean incl. padding (padding off)", pad ? (sum + nPad * padNll) / PAD_TO : sum / T, true],
    ["Sum over the sequence", sum, false],
    ["Label-smoothed mean (ε = 0.1)", cur.reduce((s, x) => s + x.smoothCE, 0) / T, true],
    ["Last step only", cur[T - 1].nll, true],
  ];

  return (
    <LabFrame title="Per-step losses through a sequence" subtitle="Next-character prediction on “the dog sat on the mat.” A smoothed character n-gram stands in for an RNN whose hidden state remembers the last few characters.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Context (memory) =" value={ctx} min={0} max={4} step={1} onChange={setCtx} format={(v) => `${v} chars`} />
            <Slider label="Smoothing α =" value={alpha} min={0.01} max={1} step={0.01} onChange={setAlpha} format={(v) => v.toFixed(2)} />
            <Toggle label={`Pad to ${PAD_TO} tokens, no mask`} checked={pad} onChange={setPad} />
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Loss at each step, −log₂ p(next char), in bits</h4>
            <div className="flex items-end gap-[3px] overflow-x-auto pb-1" role="img" aria-label="Per-character loss bars">
              {cur.map((s, i) => (
                <div key={i} className="flex w-6 shrink-0 flex-col items-center gap-1">
                  <span className="num text-[10px] text-ink-faint">{(s.nll / Math.LN2).toFixed(1)}</span>
                  <div className="w-full" style={{ height: `${(s.nll / Math.LN2 / maxBits) * 110 + 2}px`, background: s.correct ? palette.inkFaint : palette.bwd }} />
                  <span className="font-mono text-sm">{s.target === " " ? "␣" : s.target}</span>
                </div>
              ))}
              {pad &&
                Array.from({ length: Math.min(nPad, 8) }, (_, i) => (
                  <div key={`p${i}`} className="flex w-6 shrink-0 flex-col items-center gap-1 opacity-60">
                    <span className="num text-[10px] text-ink-faint">0.0</span>
                    <div className="w-full" style={{ height: "2px", background: palette.inkFaint }} />
                    <span className="font-mono text-sm text-ink-faint">∅</span>
                  </div>
                ))}
              {pad && <span className="self-center text-xs text-ink-faint">… {nPad} pads</span>}
            </div>
            <div className="mt-2">
              <Note>Each bar is the loss for predicting that character from the ones before it. Orange = the model&rsquo;s top guess was wrong. With padding on, ∅ tokens are near-certain, so they add almost nothing to the sum but still count in an unmasked mean.</Note>
            </div>
          </div>
        </div>
        <div className="grid gap-6 lg:grid-cols-2">
          <LossMatrix
            rowHeader="Reduction"
            rows={variants.map(([l], i) => ({ id: String(i), label: l, color: colors[i] }))}
            cols={[
              { id: "v", label: "Loss (nats)", better: "none" },
              { id: "p", label: "As perplexity", better: "none", fmt: (v) => (Number.isFinite(v) ? v.toFixed(2) : "n/a") },
            ]}
            values={variants.map(([, v, isMean]) => [v, isMean ? Math.exp(v) : NaN])}
            caption={`Same predictions (context ${ctx}), five ways to turn them into one number`}
          />
          <LossMatrix
            rowHeader="Memory"
            rows={CONTEXTS.map((c) => ({ id: String(c), label: `${c} chars` }))}
            cols={[
              { id: "nll", label: "Mean NLL", better: "low" },
              { id: "bpc", label: "Bits/char", better: "low" },
              { id: "ppl", label: "Perplexity", better: "low", fmt: (v) => v.toFixed(2) },
              { id: "acc", label: "Top-1 acc", better: "high", fmt: pct },
            ]}
            values={steps.map((st) => {
              const m = st.reduce((s, x) => s + x.nll, 0) / st.length;
              return [m, m / Math.LN2, Math.exp(m), st.filter((x) => x.correct).length / st.length];
            })}
            selected={String(ctx)}
            onSelect={(id) => setCtx(Number(id))}
            caption="Masked-mean metrics for each amount of memory"
          />
        </div>
      </div>
    </LabFrame>
  );
}
