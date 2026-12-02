"use client";

import { useMemo, useState, type ReactNode } from "react";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import {
  DATASETS_1D,
  makeRegression1D,
  type Dataset1D,
  type Point1D,
} from "@/lib/datasets/regression1d";
import {
  REG_LOSS_NAMES,
  regLoss,
  regressionMetrics,
  type RegLossId,
  type RegLossOpts,
} from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";
import { LossMatrix, SeriesChips, lossColors } from "./common";

export type RegFitter = (
  pts: Point1D[],
  loss: RegLossId,
  opts: RegLossOpts,
) => (x: number) => number;

const CLEAN_DATASETS: Dataset1D[] = ["linear", "curve", "sine"];

/** Push the last few points (right-hand side) down by `size` to create outliers. */
export function withOutliers(
  pts: Point1D[],
  count: number,
  size: number,
): { pts: Point1D[]; outliers: Set<number> } {
  const n = pts.length;
  const idx = [0.78, 0.84, 0.9, 0.62, 0.7, 0.95]
    .slice(0, count)
    .map((f) => Math.floor(n * f));
  const out = pts.map((p, i) =>
    idx.includes(i) ? { ...p, y: p.y - size } : p,
  );
  return { pts: out, outliers: new Set(idx) };
}

/**
 * The same model fitted once per loss on identical data (with adjustable outliers),
 * fits overlaid, then every fit scored on every metric against clean held-out data.
 */
export function RegressionLossLab({
  losses,
  initial,
  fit,
  datasets = CLEAN_DATASETS,
  initialDataset = datasets[0],
  modelNote,
  extraSettings,
}: {
  losses: RegLossId[];
  initial: RegLossId;
  fit: RegFitter;
  datasets?: Dataset1D[];
  initialDataset?: Dataset1D;
  modelNote?: ReactNode;
  extraSettings?: ReactNode;
}) {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [dataset, setDataset] = useState<Dataset1D>(initialDataset);
  const [count, setCount] = useState(3);
  const [size, setSize] = useState(1.6);
  const [delta, setDelta] = useState(0.3);
  const [tau, setTau] = useState(0.8);
  const [selected, setSelected] = useState<RegLossId>(initial);

  const opts: RegLossOpts = useMemo(
    () => ({ delta, tau, eps: 0.1 }),
    [delta, tau],
  );
  const { pts } = useMemo(
    () =>
      withOutliers(
        makeRegression1D(dataset, { n: 40, noise: 0.12, seed: 3 }),
        count,
        size,
      ),
    [dataset, count, size],
  );
  const test = useMemo(
    () => makeRegression1D(dataset, { n: 80, noise: 0.12, seed: 11 }),
    [dataset],
  );
  const fits = useMemo(
    () => losses.map((l) => fit(pts, l, opts)),
    [losses, fit, pts, opts],
  );

  const label = (l: RegLossId) =>
    l === "huber"
      ? `Huber δ=${delta}`
      : l === "quantile"
        ? `Quantile τ=${tau}`
        : REG_LOSS_NAMES[l];
  const rows = losses.map((l, i) => ({
    id: l,
    label: label(l),
    color: colors[i],
  }));
  const values = fits.map((f) => {
    const train = regressionMetrics(
      pts.map((p) => p.y),
      pts.map((p) => f(p.x)),
    );
    const clean = regressionMetrics(
      test.map((p) => p.y),
      test.map((p) => f(p.x)),
    );
    const above = test.filter((p) => p.y > f(p.x)).length / test.length;
    return [train.mse, train.mae, clean.rmse, clean.mae, clean.r2, above];
  });
  const sel = losses.indexOf(selected);

  return (
    <div className="flex flex-col gap-6">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
        <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
          <legend className="sr-only">Settings</legend>
          <Select
            label="Data"
            value={dataset}
            options={datasets}
            onChange={setDataset}
            format={(d) => DATASETS_1D[d]}
          />
          <Slider
            label="Outliers"
            value={count}
            min={0}
            max={6}
            step={1}
            onChange={setCount}
          />
          <Slider
            label="Outlier size"
            value={size}
            min={0.5}
            max={4}
            step={0.1}
            onChange={setSize}
            format={(v) => v.toFixed(1)}
          />
          {losses.includes("huber") && (
            <Slider
              label="Huber δ ="
              value={delta}
              min={0.05}
              max={1.5}
              step={0.05}
              onChange={setDelta}
              format={(v) => v.toFixed(2)}
            />
          )}
          {losses.includes("quantile") && (
            <Slider
              label="Quantile τ ="
              value={tau}
              min={0.05}
              max={0.95}
              step={0.05}
              onChange={setTau}
              format={(v) => v.toFixed(2)}
            />
          )}
          {extraSettings}
        </fieldset>

        <div className="min-w-0">
          <FunctionPlot
            points={pts}
            extent={[-1.1, 1.1, -2.6, 1.8]}
            curves={losses.map((l, i) => ({
              f: fits[i],
              color: colors[i],
              width: l === selected ? 3.5 : 1.6,
            }))}
            residualsTo={fits[sel]}
            label={`Fits under each loss; ${label(selected)} highlighted with its residuals`}
          />
          <div className="mt-3">
            <SeriesChips
              items={rows}
              selected={selected}
              onSelect={(id) => setSelected(id as RegLossId)}
            />
          </div>
          <div className="mt-2">
            <Note>
              {count > 0
                ? `${count} outlier${count > 1 ? "s" : ""} pulled down by ${size.toFixed(1)}. `
                : "No outliers. "}
              Orange lines are the highlighted fit&rsquo;s residuals.{" "}
              {modelNote}
            </Note>
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-5">
          <div>
            <h4 className="rail-heading">Penalty vs residual</h4>
            <FunctionPlot
              points={[]}
              extent={[-2.5, 2.5, -0.3, 3]}
              curves={losses.map((l, i) => ({
                f: (e: number) => regLoss(l, e, opts),
                color: colors[i],
                width: l === selected ? 3 : 1.5,
              }))}
              label="Each loss as a function of the residual"
            />
          </div>
        </div>
      </div>
      <div>
        <LossMatrix
          rows={rows}
          cols={[
            { id: "tmse", label: "Train MSE", better: "low" },
            { id: "tmae", label: "Train MAE", better: "low" },
            {
              id: "rmse",
              label: "Test RMSE",
              better: "low",
              title: "Held-out data without outliers",
            },
            {
              id: "mae",
              label: "Test MAE",
              better: "low",
              title: "Held-out data without outliers",
            },
            { id: "r2", label: "Test R²", better: "high" },
            {
              id: "above",
              label: "% above",
              better: "none",
              fmt: (v) => `${(v * 100).toFixed(0)}%`,
              title: "Share of test points above the fit (quantile coverage)",
            },
          ]}
          values={values}
          selected={selected}
          onSelect={(id) => setSelected(id as RegLossId)}
          caption="Every fit scored on every metric (test = clean held-out data)"
        />
        <div className="mt-2">
          <Note>
            Each loss tends to win the metric that matches it on the training
            data. On clean test data, the robust losses win once outliers
            appear.
          </Note>
        </div>
      </div>
    </div>
  );
}
