"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { DATASETS_2D, makeClassification2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { accuracy, fit, posterior, type VarianceMode } from "./algo";

export default function Playground() {
  const [dataset, setDataset] = useState<Dataset2D>("blobs");
  const [noise, setNoise] = useState(0.1);
  const [n, setN] = useState(200);
  const [mode, setMode] = useState<VarianceMode>("per-class");
  const [smoothing, setSmoothing] = useState(1e-9);

  const train = useMemo(() => makeClassification2D(dataset, { n, noise, seed: 21 }), [dataset, noise, n]);
  const test = useMemo(() => makeClassification2D(dataset, { n: 200, noise, seed: 1021 }), [dataset, noise]);
  const model = useMemo(() => fit(train, mode, smoothing), [train, mode, smoothing]);
  const predict = useCallback((x: number, y: number) => posterior(model, x, y), [model]);

  const overlay = model.classes.map((c, k) => {
    const color = k === 1 ? "var(--fwd)" : "var(--bwd)";
    const [sx, sy] = c.variance.map(Math.sqrt);
    return (
      <g key={k}>
        {[1, 2].map((m) => (
          <ellipse key={m} cx={c.mean[0]} cy={c.mean[1]} rx={m * sx} ry={m * sy} fill="none" stroke={color} strokeWidth={m === 1 ? 2 : 1.25} strokeDasharray={m === 2 ? "5 4" : undefined} vectorEffect="non-scaling-stroke" />
        ))}
        <path d={`M${c.mean[0] - 0.06},${c.mean[1]} L${c.mean[0] + 0.06},${c.mean[1]} M${c.mean[0]},${c.mean[1] - 0.06} L${c.mean[0]},${c.mean[1] + 0.06}`} stroke="var(--ink)" strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
      </g>
    );
  });

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={setDataset} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={noise} min={0} max={0.4} step={0.02} onChange={setNoise} format={(v) => v.toFixed(2)} />
            <Select label="Training points" value={n} options={[10, 40, 200]} onChange={setN} />
            <Select label="Variance" value={mode} options={["per-class", "shared"] as VarianceMode[]} onChange={setMode} format={(m) => (m === "per-class" ? "Per class (curved)" : "Shared (straight)")} />
            <Select label="Variance smoothing" value={smoothing} options={[1e-9, 0.01, 0.1, 1]} onChange={setSmoothing} format={(v) => (v === 1e-9 ? "1e-9 (default)" : String(v))} />
          </>
        }
        main={
          <>
            <DecisionBoundary predict={predict} points={train} overlay={overlay} label={`Gaussian Naive Bayes on ${DATASETS_2D[dataset]}`} />
            <Note>Each class’s fitted Gaussian: solid ellipse = 1 standard deviation, dashed = 2, cross = mean. The ellipses can’t tilt: that’s the independence assumption.</Note>
          </>
        }
        side={
          <>
            <table className="w-full text-sm">
              <caption className="rail-heading text-left">Fitted parameters</caption>
              <thead>
                <tr className="text-left text-xs text-ink-faint">
                  <th className="py-1 font-normal">Class</th>
                  <th className="font-normal">Prior</th>
                  <th className="font-normal">Mean (x, y)</th>
                  <th className="font-normal">Std (x, y)</th>
                </tr>
              </thead>
              <tbody>
                {model.classes.map((c, k) => (
                  <tr key={k} className="border-t border-rule">
                    <td className={`py-1.5 font-semibold ${k === 1 ? "text-fwd" : "text-bwd"}`}>{k}</td>
                    <td>{c.prior.toFixed(2)}</td>
                    <td>
                      {c.mean[0].toFixed(2)}, {c.mean[1].toFixed(2)}
                    </td>
                    <td>
                      {Math.sqrt(c.variance[0]).toFixed(2)}, {Math.sqrt(c.variance[1]).toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Stats>
              <Stat label="Training points" value={String(train.length)} />
              <Stat label="Train accuracy" value={`${(accuracy(model, train) * 100).toFixed(0)}%`} />
              <Stat label="Test accuracy" value={`${(accuracy(model, test) * 100).toFixed(0)}%`} />
            </Stats>
            <Note>Fitting is a single pass of averages, so changes apply instantly. There is nothing to step through.</Note>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
