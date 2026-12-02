"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { DATASETS_2D, makeClassification2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { usePalette } from "@/lib/viz/palette";
import { accuracy, knnProb, type Metric, type Weighting } from "./algo";

const K_RANGE = Array.from({ length: 16 }, (_, i) => 2 * i + 1);

export default function Playground() {
  const [dataset, setDataset] = useState<Dataset2D>("moons");
  const [noise, setNoise] = useState(0.2);
  const [k, setK] = useState(5);
  const [metric, setMetric] = useState<Metric>("euclidean");
  const [weighting, setWeighting] = useState<Weighting>("uniform");
  const [query, setQuery] = useState<{ x: number; y: number } | null>({ x: 0.15, y: 0.1 });
  const palette = usePalette();

  const train = useMemo(() => makeClassification2D(dataset, { n: 200, noise, seed: 11 }), [dataset, noise]);
  const test = useMemo(() => makeClassification2D(dataset, { n: 200, noise, seed: 1011 }), [dataset, noise]);
  const options = useMemo(() => ({ k, metric, weighting }), [k, metric, weighting]);
  const predict = useCallback((x: number, y: number) => knnProb(train, x, y, options).p, [train, options]);

  const curve = useMemo(
    () => K_RANGE.map((kk) => ({ k: kk, train: accuracy(train, train, { k: kk, metric, weighting }), test: accuracy(train, test, { k: kk, metric, weighting }) })),
    [train, test, metric, weighting],
  );
  const current = curve.find((c) => c.k === k) ?? { train: accuracy(train, train, options), test: accuracy(train, test, options) };

  const vote = query ? knnProb(train, query.x, query.y, options) : null;
  const ringed = useMemo(() => new Set(vote?.neighbours.map((n) => n.index) ?? []), [vote]);
  const extraPoints = useMemo(() => (query ? [{ x: query.x, y: query.y, color: palette.ink, hollow: true, r: 7 }] : []), [query, palette]);
  const ones = vote ? vote.neighbours.filter((n) => train[n.index].label === 1).length : 0;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={setDataset} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={noise} min={0} max={0.4} step={0.02} onChange={setNoise} format={(v) => v.toFixed(2)} />
            <Slider label="Neighbours k =" value={k} min={1} max={31} step={2} onChange={setK} />
            <Select label="Weighting" value={weighting} options={["uniform", "distance"] as Weighting[]} onChange={setWeighting} format={(w) => (w === "uniform" ? "Equal votes" : "By 1 / distance")} />
            <Select label="Distance" value={metric} options={["euclidean", "manhattan"] as Metric[]} onChange={setMetric} format={(m) => (m === "euclidean" ? "Euclidean" : "Manhattan")} />
          </>
        }
        main={
          <>
            <DecisionBoundary
              predict={predict}
              points={train}
              ringed={ringed}
              extraPoints={extraPoints}
              resolution={80}
              onPick={(x, y) => setQuery({ x, y })}
              overlay={
                query && vote
                  ? vote.neighbours.map((n) => (
                      <line key={n.index} x1={query.x} y1={query.y} x2={train[n.index].x} y2={train[n.index].y} stroke="var(--ink)" strokeWidth={1.25} vectorEffect="non-scaling-stroke" />
                    ))
                  : null
              }
              label={`k-NN boundary with k = ${k}. Click to place a query point.`}
            />
            <Note>Click the plot to move the query point (the ink ring). Its {k} nearest neighbours are ringed and joined to it.</Note>
          </>
        }
        side={
          <>
            {vote && query && (
              <p className="text-sm leading-relaxed text-ink-soft" aria-live="polite">
                <span className="font-semibold text-ink">Vote at ({query.x.toFixed(2)}, {query.y.toFixed(2)}):</span> {ones} of {k} neighbours are{" "}
                <span className="font-semibold text-fwd">class 1</span>
                {weighting === "distance" ? ", weighted by closeness" : ""}, so P(class 1) = {vote.p.toFixed(2)} and the answer is{" "}
                <span className={`font-semibold ${vote.p >= 0.5 ? "text-fwd" : "text-bwd"}`}>class {vote.p >= 0.5 ? 1 : 0}</span>.
              </p>
            )}
            <SeriesChart
              series={[
                { label: "Train accuracy", data: curve.map((c) => ({ x: c.k, y: c.train })) },
                { label: "Test accuracy", data: curve.map((c) => ({ x: c.k, y: c.test })), color: "var(--ink-faint)", dash: "4 3" },
              ]}
              yRange={[0.5, 1]}
              markerX={k}
              xLabel="k from 1 to 31"
              label="Train and test accuracy for each k"
            />
            <Stats>
              <Stat label="k" value={String(k)} />
              <Stat label="Train accuracy" value={`${(current.train * 100).toFixed(0)}%`} />
              <Stat label="Test accuracy" value={`${(current.test * 100).toFixed(0)}%`} />
            </Stats>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
