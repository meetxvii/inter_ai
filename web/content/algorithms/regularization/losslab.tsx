"use client";

import { useMemo, useState } from "react";
import { Bars, LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { makeRegression1D } from "@/lib/datasets/regression1d";
import { fitPenalized } from "@/lib/ml/penalized";
import { usePalette } from "@/lib/viz/palette";

const DEG = 9;
/** Legendre polynomials P₁…P₉ plus a bias: well-conditioned on [−1, 1], so the solver reaches the real least-squares fit. */
const phi = (x: number) => {
  const P = [1, x];
  for (let k = 1; k < DEG; k++) P.push(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1));
  return [...P.slice(1, DEG + 1), 1];
};
const PENALTIES = ["none", "l2", "l1", "enet"] as const;
type Pen = (typeof PENALTIES)[number];
const NAMES: Record<Pen, string> = { none: "No penalty", l2: "L2 (ridge)", l1: "L1 (lasso)", enet: "Elastic net (α = 0.5)" };
const split = (p: Pen, lam: number): [number, number] => (p === "none" ? [0, 0] : p === "l2" ? [0, lam] : p === "l1" ? [lam, 0] : [lam / 2, lam / 2]);
const LAMS = Array.from({ length: 13 }, (_, i) => 10 ** (-5 + i * 0.4));

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [logLam, setLogLam] = useState(-3);
  const [sel, setSel] = useState<Pen>("l1");
  const lam = 10 ** logLam;

  const train = useMemo(() => makeRegression1D("sine", { n: 12, noise: 0.18, seed: 7 }), []);
  const test = useMemo(() => makeRegression1D("sine", { n: 100, noise: 0.18, seed: 41 }), []);
  const X = useMemo(() => train.map((p) => phi(p.x)), [train]);
  const y = train.map((p) => p.y);
  const mse = (w: number[], pts: { x: number; y: number }[]) => pts.reduce((s, p) => s + (phi(p.x).reduce((a, v, j) => a + v * w[j], 0) - p.y) ** 2, 0) / pts.length;

  const fits = useMemo(() => PENALTIES.map((p) => fitPenalized(X, y, ...split(p, lam), 5000)), [X, y, lam]);
  const curve = useMemo(
    () => PENALTIES.filter((p) => p !== "none").map((p) => ({ p, data: LAMS.map((l) => ({ x: Math.log10(l), y: mse(fitPenalized(X, y, ...split(p, l), 2500), test) })) })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [X, test],
  );
  const rows = PENALTIES.map((p, i) => ({ id: p, label: NAMES[p], color: colors[i] }));
  const w = fits[PENALTIES.indexOf(sel)];

  return (
    <LabFrame title="Same model, four penalised losses" subtitle="A degree-9 polynomial (Legendre basis P₁…P₉) fitted to 12 noisy points of a sine wave, minimising MSE + λ·penalty. Proximal gradient makes L1 zeros exact.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="flex flex-col gap-3">
            <legend className="sr-only">Settings</legend>
            <Slider label="λ =" value={logLam} min={-5} max={0} step={0.1} onChange={setLogLam} format={(v) => (10 ** v).toExponential(1)} />
            <Note>Training loss always prefers λ = 0; only held-out data can tell you how much penalty helps.</Note>
          </fieldset>
          <div className="min-w-0">
            <FunctionPlot
              points={train}
              extent={[-1.1, 1.1, -1.6, 1.6]}
              curves={fits.map((wf, i) => ({ f: (x: number) => phi(x).reduce((a, v, j) => a + v * wf[j], 0), color: colors[i], width: PENALTIES[i] === sel ? 3.25 : 1.4 }))}
              label="Polynomial fits under each penalty"
            />
            <div className="mt-3">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Pen)} />
            </div>
          </div>
          <div className="flex min-w-0 flex-col gap-4">
            <div>
              <h4 className="rail-heading">Coefficients of {NAMES[sel]}</h4>
              <Bars
                label="Polynomial coefficients"
                fmt={(v) => (v === 0 ? "0 (exact)" : v.toFixed(2))}
                items={w.slice(0, DEG).map((v, k) => ({ label: `P${k + 1}`, value: v, color: v >= 0 ? palette.fwd : palette.bwd }))}
              />
              <p className="mt-1 text-xs text-ink-faint">Blue = positive weight, orange = negative.</p>
            </div>
          </div>
        </div>
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          <LossMatrix
            rowHeader="Penalty"
            rows={rows}
            cols={[
              { id: "tr", label: "Train MSE", better: "low" },
              { id: "te", label: "Test MSE", better: "low" },
              { id: "l2", label: "‖w‖₂", better: "none" },
              { id: "l1", label: "‖w‖₁", better: "none" },
              { id: "z", label: "Zeros", better: "none", fmt: (v) => v.toFixed(0) },
            ]}
            values={fits.map((wf) => [mse(wf, train), mse(wf, test), Math.hypot(...wf.slice(0, DEG)), wf.slice(0, DEG).reduce((s, v) => s + Math.abs(v), 0), wf.slice(0, DEG).filter((v) => v === 0).length])}
            selected={sel}
            onSelect={(id) => setSel(id as Pen)}
            caption={`At λ = ${lam.toExponential(1)}`}
          />
          <div>
            <h4 className="rail-heading">Validation curve: test MSE vs log₁₀ λ</h4>
            <XYPlot
              series={curve.map((c) => ({ id: c.p, data: c.data, color: colors[PENALTIES.indexOf(c.p)], width: c.p === sel ? 2.5 : 1.4 }))}
              hlines={[{ y: mse(fits[0], test) }]}
              points={[{ x: logLam, y: mse(fits[PENALTIES.indexOf(sel)], test), color: palette.ink }]}
              xRange={[-5, 0]}
              yRange={[0, 0.4]}
              height={170}
              xLabel="log₁₀ λ"
              yLabel="test MSE"
              label="Test MSE against the penalty strength for each penalty; dashed line = no penalty"
            />
          </div>
        </div>
      </div>
    </LabFrame>
  );
}
