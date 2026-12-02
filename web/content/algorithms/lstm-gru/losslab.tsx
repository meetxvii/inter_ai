"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { createRng } from "@/lib/engine/random";
import { REG_LOSS_NAMES, fitLinear, regLossGrad, type RegLossId } from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";

const LOSSES: RegLossId[] = ["mse", "mae", "huber", "quantile"];
const N = 168;
const SPLIT = 120;
const P = 12; // seasonal period and number of lags
const SPIKES = [30, 47, 63, 81, 98, 110];

/** Weekly-ish seasonal demand around 10 with noise; optional positive spikes in the training part. */
export function series(nSpikes: number, size: number) {
  const rng = createRng(4);
  const y = Array.from({ length: N }, (_, t) => 10 + 2.5 * Math.sin((2 * Math.PI * t) / P) + 1.2 * Math.cos((4 * Math.PI * t) / P) + rng.normal() * 0.5);
  for (const t of SPIKES.slice(0, nSpikes)) y[t] += size;
  return y;
}

/** Linear autoregressive one-step forecaster on the last P values (the readout an LSTM would learn), fitted under each loss. */
export function forecasts(y: number[], loss: RegLossId, tau: number) {
  const X: number[][] = [];
  const T: number[] = [];
  for (let t = P; t < SPLIT; t++) {
    X.push([...y.slice(t - P, t).map((v) => v - 10), 1]);
    T.push(y[t]);
  }
  const w = fitLinear(X, (pred, i) => regLossGrad(loss, T[i] - pred, { delta: 1, tau }), { epochs: 1500, lr: 0.03 });
  return y.map((_, t) => (t < P ? NaN : [...y.slice(t - P, t).map((v) => v - 10), 1].reduce((s, v, j) => s + v * w[j], 0)));
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [nSpikes, setNSpikes] = useState(3);
  const [size, setSize] = useState(8);
  const [tau, setTau] = useState(0.9);
  const [sel, setSel] = useState<RegLossId>("mse");
  const y = useMemo(() => series(nSpikes, size), [nSpikes, size]);
  const preds = useMemo(() => LOSSES.map((l) => forecasts(y, l, tau)), [y, tau]);
  const naiveScale = useMemo(() => {
    let s = 0;
    for (let t = P; t < SPLIT; t++) s += Math.abs(y[t] - y[t - P]);
    return s / (SPLIT - P);
  }, [y]);
  const test = y.map((v, t) => ({ v, t })).slice(SPLIT);
  const values = preds.map((p) => {
    const e = test.map(({ v, t }) => v - p[t]);
    const mae = e.reduce((s, x) => s + Math.abs(x), 0) / e.length;
    const rmse = Math.sqrt(e.reduce((s, x) => s + x * x, 0) / e.length);
    const mape = (100 * test.reduce((s, { v, t }) => s + Math.abs((v - p[t]) / v), 0)) / test.length;
    const smape = (100 * test.reduce((s, { v, t }) => s + (2 * Math.abs(v - p[t])) / (Math.abs(v) + Math.abs(p[t])), 0)) / test.length;
    const above = test.filter(({ v, t }) => v > p[t]).length / test.length;
    return [rmse, mae, mape, smape, mae / naiveScale, above];
  });
  const label = (l: RegLossId) => (l === "quantile" ? `Quantile τ=${tau}` : l === "huber" ? "Huber δ=1" : REG_LOSS_NAMES[l]);
  const rows = LOSSES.map((l, i) => ({ id: l, label: label(l), color: colors[i] }));

  return (
    <LabFrame title="One forecaster, four losses" subtitle="One-step-ahead forecasts of a seasonal demand series from its last 12 values, fitted on the first 120 steps and scored on the last 48.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Demand spikes in training" value={nSpikes} min={0} max={6} step={1} onChange={setNSpikes} />
            <Slider label="Spike size" value={size} min={2} max={15} step={1} onChange={setSize} />
            <Slider label="Quantile τ =" value={tau} min={0.1} max={0.95} step={0.05} onChange={setTau} format={(v) => v.toFixed(2)} />
          </fieldset>
          <div className="min-w-0">
            <XYPlot
              series={[
                { id: "y", data: y.map((v, t) => ({ x: t, y: v })), color: palette.inkFaint, width: 1.25 },
                ...preds.map((p, i) => ({ id: LOSSES[i], data: p.map((v, t) => ({ x: t, y: v })).slice(SPLIT - 24), color: colors[i], width: LOSSES[i] === sel ? 2.75 : 1.25 })),
              ]}
              points={SPIKES.slice(0, nSpikes).map((t) => ({ x: t, y: y[t], color: palette.bwd, r: 3.5 }))}
              hlines={[]}
              xRange={[0, N]}
              yRange={[4, 18 + size * 0.6]}
              height={220}
              xLabel="time"
              label="Demand series in grey, with each loss's forecasts over the last part; spikes marked"
            />
            <div className="mt-3">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as RegLossId)} />
            </div>
            <div className="mt-2">
              <Note>Grey: the series (training = first 120 steps). Orange dots: spikes. Coloured: one-step forecasts from step 96 on; the last 48 steps are the test period, which has no spikes.</Note>
            </div>
          </div>
        </div>
        <LossMatrix
          rows={rows}
          cols={[
            { id: "rmse", label: "RMSE", better: "low" },
            { id: "mae", label: "MAE", better: "low" },
            { id: "mape", label: "MAPE", better: "low", fmt: (v) => `${v.toFixed(1)}%` },
            { id: "smape", label: "sMAPE", better: "low", fmt: (v) => `${v.toFixed(1)}%` },
            { id: "mase", label: "MASE", better: "low", title: "MAE / in-sample MAE of the seasonal naive forecast (y[t−12])" },
            { id: "above", label: "% above", better: "none", fmt: (v) => `${(v * 100).toFixed(0)}%`, title: "Share of test points above the forecast" },
          ]}
          values={values}
          selected={sel}
          onSelect={(id) => setSel(id as RegLossId)}
          caption="Test period (last 48 steps)"
        />
      </div>
    </LabFrame>
  );
}
