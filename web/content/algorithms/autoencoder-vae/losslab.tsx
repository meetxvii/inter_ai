"use client";

import { useState } from "react";
import { LabFrame, LabTabs, LossMatrix, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { vaeOptimum } from "@/lib/ml/vaetheory";
import { usePalette } from "@/lib/viz/palette";

function RateView() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [logBeta, setLogBeta] = useState(0);
  const [sigma2, setSigma2] = useState(0.1);
  const beta = 10 ** logBeta;
  const o = vaeOptimum(beta, sigma2);
  const curve = Array.from({ length: 60 }, (_, i) => {
    const R = (i / 59) * 3;
    return { x: R, y: Math.exp(-2 * R) };
  });
  const betas = [0.1, 0.3, 1, 3, 10, 30];
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
      <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
        <legend className="sr-only">Settings</legend>
        <Slider label="KL weight β =" value={logBeta} min={-1.5} max={1.5} step={0.05} onChange={setLogBeta} format={(v) => (10 ** v).toFixed(2)} />
        <Slider label="Decoder variance σ² =" value={sigma2} min={0.02} max={1} step={0.01} onChange={setSigma2} format={(v) => v.toFixed(2)} />
        <Note>Collapse threshold β* = 1/σ² = {(1 / sigma2).toFixed(1)}. With MSE reconstruction, σ² plays the same role as 1/β.</Note>
      </fieldset>
      <div>
        <h4 className="rail-heading">Optimal rate vs distortion</h4>
        <XYPlot
          series={[{ id: "rd", data: curve, color: palette.inkFaint, width: 1.75 }]}
          points={[{ x: o.rate, y: o.distortion, color: o.collapsed ? palette.bwd : colors[0], r: 6 }]}
          xRange={[0, 3]}
          yRange={[0, 1.05]}
          height={200}
          xLabel="rate = KL (nats)"
          yLabel="distortion (MSE)"
          label="Rate-distortion curve D = exp(−2R) with the optimum for the current β and σ²"
        />
        <Note>
          Every (β, σ²) lands somewhere on D = e<sup>−2R</sup>. {o.collapsed ? "Collapsed: the encoder ignores x, the KL is 0, and the decoder outputs the mean." : `Rate ${o.rate.toFixed(2)} nats, distortion ${o.distortion.toFixed(3)}.`}
        </Note>
      </div>
      <LossMatrix
        rowHeader="β"
        rows={betas.map((b) => ({ id: String(b), label: `β = ${b}` }))}
        cols={[
          { id: "r", label: "Rate (KL)", better: "none" },
          { id: "d", label: "Distortion", better: "low" },
          { id: "a", label: "Latent used?", better: "none", fmt: (v) => (v ? "yes" : "collapsed") },
          { id: "l", label: "Neg. ELBO", better: "none", title: "D/(2σ²) + KL (β = 1): the true bound for this σ²" },
        ]}
        values={betas.map((b) => {
          const x = vaeOptimum(b, sigma2);
          return [x.rate, x.distortion, x.collapsed ? 0 : 1, x.distortion / (2 * sigma2) + x.rate];
        })}
        caption={`Optimal encoder/decoder for each β at σ² = ${sigma2.toFixed(2)}`}
      />
    </div>
  );
}

const W = 16;
const imgA = Array.from({ length: W }, (_, i) => (i >= 5 && i < 8 ? 1 : 0));
const imgB = Array.from({ length: W }, (_, i) => (i >= 10 && i < 13 ? 1 : 0));

function Strip({ v, label }: { v: number[]; label: string }) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-28 shrink-0 text-xs text-ink-soft">{label}</span>
      <div className="flex" role="img" aria-label={label}>
        {v.map((x, i) => (
          <span key={i} className="block size-5 border border-rule" style={{ background: `color-mix(in srgb, var(--ink) ${Math.round(x * 100)}%, var(--paper-raised))` }} />
        ))}
      </div>
    </div>
  );
}

function BlurView() {
  const [w, setW] = useState(0.5);
  const mean = imgA.map((a, i) => w * a + (1 - w) * imgB[i]);
  const median = imgA.map((a, i) => (w > 0.5 ? a : w < 0.5 ? imgB[i] : (a + imgB[i]) / 2));
  const candidates: [string, number[]][] = [
    ["Mean image", mean],
    ["Median image", median],
    ["Outcome A", imgA],
    ["Outcome B", imgB],
  ];
  const clip = (p: number) => Math.min(1 - 1e-4, Math.max(1e-4, p));
  const expected = (pred: number[], f: (t: number, p: number) => number) => pred.reduce((s, p, i) => s + w * f(imgA[i], p) + (1 - w) * f(imgB[i], p), 0);
  const values = candidates.map(([, pred]) => [
    expected(pred, (t, p) => (t - p) ** 2),
    expected(pred, (t, p) => Math.abs(t - p)),
    expected(pred, (t, p) => -(t * Math.log(clip(p)) + (1 - t) * Math.log(1 - clip(p)))),
  ]);
  return (
    <div className="grid gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
      <fieldset className="flex flex-col gap-3">
        <legend className="sr-only">Settings</legend>
        <Slider label="P(outcome A) =" value={w} min={0} max={1} step={0.05} onChange={setW} format={(v) => v.toFixed(2)} />
        <Note>The same input can be followed by either image (say, an object that might be on the left or the right). The decoder must commit to one output.</Note>
      </fieldset>
      <div className="flex flex-col gap-2">
        {candidates.map(([l, v]) => (
          <Strip key={l} v={v} label={l} />
        ))}
      </div>
      <LossMatrix
        rowHeader="Output"
        rows={candidates.map(([l]) => ({ id: l, label: l }))}
        cols={[
          { id: "mse", label: "E[MSE]", better: "low" },
          { id: "l1", label: "E[L1]", better: "low" },
          { id: "bce", label: "E[BCE]", better: "low" },
        ]}
        values={values}
        caption="Expected loss of each output over the two possible targets"
      />
    </div>
  );
}

export default function LossLab() {
  return (
    <LabFrame title="Rate, distortion and blur" subtitle="Two exact calculations: the optimal 1-D linear-Gaussian VAE for any β, and the output each reconstruction loss prefers when the target is ambiguous.">
      <LabTabs
        tabs={[
          { id: "rate", label: "β and the rate", render: () => <RateView /> },
          { id: "blur", label: "Blur", render: () => <BlurView /> },
        ]}
      />
    </LabFrame>
  );
}
