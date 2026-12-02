"use client";

import { useMemo, useState } from "react";
import { Note, Select, Slider, Stat } from "@/components/viz/Controls";
import { createRng } from "@/lib/engine/random";
import { crossEntropy, focalMulti, inTopK, multiBrier, multiHinge, softmax } from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";
import { Bars, LossMatrix, XYPlot, f3, lossColors, pct } from "./common";

export type SoftmaxLossId = "ce" | "smooth" | "focal" | "hinge" | "brier";

export const SOFTMAX_LOSS_NAMES: Record<SoftmaxLossId, string> = {
  ce: "Cross-entropy",
  smooth: "Label-smoothed CE",
  focal: "Focal",
  hinge: "Multiclass hinge",
  brier: "Brier (MSE on p)",
};

function lossOf(id: SoftmaxLossId, z: number[], t: number, o: { eps: number; gamma: number; T: number }): number {
  const p = softmax(z, o.T);
  switch (id) {
    case "ce":
      return crossEntropy(p, t);
    case "smooth":
      return crossEntropy(p, t, o.eps);
    case "focal":
      return focalMulti(p, t, o.gamma);
    case "hinge":
      return multiHinge(
        z.map((v) => v / o.T),
        t,
      );
    case "brier":
      return multiBrier(p, t);
  }
}

/** dLoss/dz by central differences: exact enough for display and valid for every loss. */
function gradOf(id: SoftmaxLossId, z: number[], t: number, o: { eps: number; gamma: number; T: number }): number[] {
  const h = 1e-4;
  return z.map((_, k) => {
    const a = z.slice();
    const b = z.slice();
    a[k] += h;
    b[k] -= h;
    return (lossOf(id, a, t, o) - lossOf(id, b, t, o)) / (2 * h);
  });
}

/**
 * Multiclass loss lab. "One prediction": drag logits and watch every loss and the
 * highlighted loss's gradient per logit. "A whole eval set": scale the logits with a
 * temperature and see that accuracy never moves while NLL, perplexity and calibration do.
 */
export function SoftmaxLossLab({
  classes,
  initialLogits,
  initialTarget = 0,
  losses = ["ce", "smooth", "focal", "hinge", "brier"],
  setLabel = "eval set",
  showPerplexity = false,
  evalClasses,
  topK = 3,
}: {
  classes: string[];
  initialLogits: number[];
  initialTarget?: number;
  losses?: SoftmaxLossId[];
  setLabel?: string;
  showPerplexity?: boolean;
  /** Number of classes in the synthetic eval set (defaults to the number of logit sliders). */
  evalClasses?: number;
  topK?: number;
}) {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [z, setZ] = useState(initialLogits);
  const [target, setTarget] = useState(initialTarget);
  const [eps, setEps] = useState(0.1);
  const [gamma, setGamma] = useState(2);
  const [T, setT] = useState(1);
  const [hl, setHl] = useState<SoftmaxLossId>(losses[0]);
  const o = { eps, gamma, T };
  const p = softmax(z, T);
  const grad = gradOf(hl, z, target, o);
  const gMax = Math.max(0.05, ...grad.map(Math.abs));

  return (
    <div className="flex flex-col gap-8">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
        <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
          <legend className="sr-only">Logits</legend>
          <Select label="True class" value={target} options={classes.map((_, i) => i)} onChange={setTarget} format={(i) => classes[i]} />
          {classes.map((c, i) => (
            <Slider
              key={c}
              label={`Logit ${c} =`}
              value={z[i]}
              min={-4}
              max={6}
              step={0.1}
              onChange={(v) => setZ(z.map((x, k) => (k === i ? v : x)))}
              format={(v) => v.toFixed(1)}
            />
          ))}
        </fieldset>
        <div className="flex min-w-0 flex-col gap-5">
          <div>
            <h4 className="rail-heading">Softmax probabilities (T = {T.toFixed(2)})</h4>
            <Bars
              label="Predicted probability per class"
              max={1}
              items={classes.map((c, i) => ({ label: c, value: p[i], color: i === target ? palette.fwd : palette.inkFaint, strong: i === target }))}
            />
            <p className="mt-1 text-xs text-ink-faint">Blue = the true class.</p>
          </div>
          <div>
            <h4 className="rail-heading">Gradient of {SOFTMAX_LOSS_NAMES[hl]} per logit</h4>
            <Bars
              label="dLoss/dlogit"
              max={gMax}
              fmt={(v) => (v >= 0 ? "+" : "") + v.toFixed(3)}
              items={classes.map((c, i) => ({ label: c, value: grad[i], color: palette.bwd, strong: i === target }))}
            />
            <p className="mt-1 text-xs text-ink-faint">
              Orange = gradient. Gradient descent moves each logit against its sign: the true class&rsquo;s gradient is negative (push up), the others positive.
            </p>
          </div>
        </div>
        <div className="flex min-w-0 flex-col gap-4">
          <LossMatrix
            rowHeader="Loss"
            rows={losses.map((l, i) => ({ id: l, label: SOFTMAX_LOSS_NAMES[l], color: colors[i] }))}
            cols={[
              { id: "v", label: "Value", better: "none" },
              { id: "g", label: "|∇z| total", better: "none", title: "Size of the gradient across all logits" },
            ]}
            values={losses.map((l) => [lossOf(l, z, target, o), gradOf(l, z, target, o).reduce((s, g) => s + Math.abs(g), 0)])}
            selected={hl}
            onSelect={(id) => setHl(id as SoftmaxLossId)}
            caption="Every loss for this one prediction"
          />
          <div className="grid grid-cols-2 gap-x-4 gap-y-3">
            {losses.includes("smooth") && <Slider label="Smoothing ε =" value={eps} min={0} max={0.4} step={0.01} onChange={setEps} format={(v) => v.toFixed(2)} />}
            {losses.includes("focal") && <Slider label="Focal γ =" value={gamma} min={0} max={5} step={0.5} onChange={setGamma} format={(v) => v.toFixed(1)} />}
            <Slider label="Temperature T =" value={T} min={0.25} max={4} step={0.05} onChange={setT} format={(v) => v.toFixed(2)} />
          </div>
          <Note>
            Make the true class&rsquo;s logit the largest by a lot: cross-entropy keeps shrinking toward 0, label smoothing bottoms out above 0, focal and hinge go silent. Make another class win confidently and every loss but Brier grows steeply.
          </Note>
        </div>
      </div>
      <EvalSet classes={evalClasses ?? classes.length} label={setLabel} showPerplexity={showPerplexity} topK={topK} />
    </div>
  );
}

/** Synthetic eval set: logits = skill·onehot(true) + noise, then divided by a temperature. */
function EvalSet({ classes: K, label, showPerplexity, topK }: { classes: number; label: string; showPerplexity: boolean; topK: number }) {
  const palette = usePalette();
  const [skill, setSkill] = useState(2.5);
  const [T, setT] = useState(0.5);
  const base = useMemo(() => {
    const rng = createRng(23);
    return Array.from({ length: 500 }, () => {
      const t = rng.int(K);
      return { t, z: Array.from({ length: K }, (_, k) => (k === t ? skill : 0) + rng.normal() * 1.6) };
    });
  }, [K, skill]);
  const evalAt = (temp: number) => {
    let nll = 0;
    let top1 = 0;
    let top3 = 0;
    let brier = 0;
    const bins = Array.from({ length: 10 }, () => ({ c: 0, a: 0, n: 0 }));
    for (const { t, z } of base) {
      const p = softmax(z, temp);
      nll += crossEntropy(p, t);
      const conf = Math.max(...p);
      const right = p[t] === conf;
      if (right) top1++;
      if (inTopK(p, t, topK)) top3++;
      brier += multiBrier(p, t);
      const b = Math.min(9, Math.floor(conf * 10));
      bins[b].c += conf;
      bins[b].a += right ? 1 : 0;
      bins[b].n++;
    }
    const n = base.length;
    const ece = bins.reduce((s, b) => s + (b.n ? (b.n / n) * Math.abs(b.c / b.n - b.a / b.n) : 0), 0);
    return { nll: nll / n, top1: top1 / n, top3: top3 / n, brier: brier / n, ece, bins: bins.filter((b) => b.n > 0).map((b) => ({ x: b.c / b.n, y: b.a / b.n })) };
  };
  const cur = evalAt(T);
  const sweep = useMemo(() => {
    const Ts = Array.from({ length: 40 }, (_, i) => 0.2 + i * 0.1);
    return Ts.map((t) => ({ t, ...evalAt(t) }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, topK]);
  const bestT = sweep.reduce((a, b) => (b.nll < a.nll ? b : a));
  const c = lossColors(palette);
  return (
    <div className="border-t border-rule pt-6">
      <h4 className="text-base font-bold">A whole {label}: temperature changes the losses, not the accuracy</h4>
      <p className="mt-0.5 max-w-[80ch] text-sm text-ink-soft">
        500 synthetic predictions over {K} classes. Dividing every logit by T never changes which class wins, so top-1 and top-{topK} accuracy stay fixed while NLL, ECE and Brier move. Fitting T on validation data is called <strong>temperature scaling</strong>.
      </p>
      <div className="mt-4 grid gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
        <div className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
          <Slider label="Model skill" value={skill} min={0.5} max={5} step={0.25} onChange={setSkill} format={(v) => v.toFixed(2)} />
          <Slider label="Temperature T =" value={T} min={0.2} max={4} step={0.05} onChange={setT} format={(v) => v.toFixed(2)} />
          <button type="button" className="btn h-9 px-3 text-sm" onClick={() => setT(Math.round(bestT.t * 100) / 100)}>
            Fit T (min NLL: {bestT.t.toFixed(1)})
          </button>
        </div>
        <div>
          <dl className="grid grid-cols-3 gap-3">
            <Stat label="Top-1 acc" value={pct(cur.top1)} />
            <Stat label={`Top-${topK} acc`} value={pct(cur.top3)} />
            <Stat label="NLL (nats)" value={f3(cur.nll)} />
            {showPerplexity && <Stat label="Perplexity" value={Math.exp(cur.nll).toFixed(2)} />}
            <Stat label="ECE" value={f3(cur.ece)} />
            <Stat label="Brier" value={f3(cur.brier)} />
          </dl>
          <div className="mt-4">
            <h5 className="rail-heading">Loss vs temperature</h5>
            <XYPlot
              series={[
                { id: "nll", data: sweep.map((s) => ({ x: s.t, y: s.nll })), color: c[0] },
                { id: "ece", data: sweep.map((s) => ({ x: s.t, y: s.ece * 5 })), color: c[1] },
                { id: "acc", data: sweep.map((s) => ({ x: s.t, y: s.top1 * 3 })), color: palette.inkFaint, dash: "4 3" },
              ]}
              points={[{ x: T, y: cur.nll, color: c[0] }]}
              xRange={[0.2, 4.1]}
              yRange={[0, 3.2]}
              height={150}
              xLabel="temperature"
              label="NLL, ECE (×5) and top-1 accuracy (×3) against temperature"
            />
            <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-ink-soft">
              <span style={{ color: c[0] }}>━ NLL</span>
              <span style={{ color: c[1] }}>━ ECE ×5</span>
              <span>┅ top-1 accuracy ×3 (flat)</span>
            </p>
          </div>
        </div>
        <div>
          <h5 className="rail-heading">Reliability: confidence vs accuracy</h5>
          <XYPlot series={[{ id: "rel", data: cur.bins, color: c[0], width: 2.5 }]} points={cur.bins.map((b) => ({ ...b, color: c[0], r: 3 }))} xRange={[0, 1]} yRange={[0, 1]} diagonal xLabel="confidence (max p)" yLabel="accuracy" label="Reliability diagram" height={200} />
          <Note>Below the diagonal = over-confident (T too small); above = under-confident.</Note>
        </div>
      </div>
    </div>
  );
}
