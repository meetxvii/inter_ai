"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, lossColors, pct } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { PlaneView } from "@/components/viz/PlaneView";
import { DATASETS_2D, makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { auc, binaryMetrics, brier, confusion, logLoss } from "@/lib/ml/losses";
import { mix, usePalette } from "@/lib/viz/palette";

const METRICS = ["euclidean", "manhattan", "chebyshev", "cosine", "mahalanobis"] as const;
type DistId = (typeof METRICS)[number];
const NAMES: Record<DistId, string> = { euclidean: "Euclidean", manhattan: "Manhattan", chebyshev: "Chebyshev", cosine: "Cosine", mahalanobis: "Mahalanobis" };

type Dist = (ax: number, ay: number, bx: number, by: number) => number;

/** Distances where feature y is measured in units `s` times smaller (values multiplied by s). */
export function makeDist(id: DistId, s: number, train: LabeledPoint[]): Dist {
  switch (id) {
    case "euclidean":
      return (ax, ay, bx, by) => Math.hypot(ax - bx, s * (ay - by));
    case "manhattan":
      return (ax, ay, bx, by) => Math.abs(ax - bx) + s * Math.abs(ay - by);
    case "chebyshev":
      return (ax, ay, bx, by) => Math.max(Math.abs(ax - bx), s * Math.abs(ay - by));
    case "cosine":
      return (ax, ay, bx, by) => {
        const na = Math.hypot(ax, s * ay) || 1e-9;
        const nb = Math.hypot(bx, s * by) || 1e-9;
        return 1 - (ax * bx + s * s * ay * by) / (na * nb);
      };
    case "mahalanobis": {
      // covariance of the (scaled) training features, inverted
      const n = train.length;
      const mx = train.reduce((a, p) => a + p.x, 0) / n;
      const my = train.reduce((a, p) => a + s * p.y, 0) / n;
      let sxx = 0;
      let syy = 0;
      let sxy = 0;
      for (const p of train) {
        const dx = p.x - mx;
        const dy = s * p.y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
      }
      sxx /= n;
      syy /= n;
      sxy /= n;
      const det = sxx * syy - sxy * sxy || 1e-12;
      const [ia, ib, ic] = [syy / det, -sxy / det, sxx / det];
      return (ax, ay, bx, by) => {
        const dx = ax - bx;
        const dy = s * (ay - by);
        return Math.sqrt(Math.max(0, ia * dx * dx + 2 * ib * dx * dy + ic * dy * dy));
      };
    }
  }
}

/** Smoothed vote share (votes₁ + 1) / (k + 2) among the k nearest training points. */
export function knnProb(train: LabeledPoint[], dist: Dist, k: number, x: number, y: number): number {
  const best: { d: number; l: number }[] = [];
  for (const p of train) {
    const d = dist(x, y, p.x, p.y);
    let i: number;
    if (best.length < k) {
      best.push({ d, l: p.label });
      i = best.length - 1;
    } else if (d < best[k - 1].d) {
      i = k - 1;
      best[i] = { d, l: p.label };
    } else continue;
    while (i > 0 && best[i - 1].d > best[i].d) {
      [best[i - 1], best[i]] = [best[i], best[i - 1]];
      i--;
    }
  }
  const votes = best.reduce((a, b) => a + b.l, 0);
  return (votes + 1) / (k + 2);
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [dataset, setDataset] = useState<Dataset2D>("moons");
  const [k, setK] = useState(7);
  const [scale, setScale] = useState(1);
  const [sel, setSel] = useState<DistId>("euclidean");

  const train = useMemo(() => makeClassification2D(dataset, { n: 200, noise: 0.15, seed: 6 }), [dataset]);
  const test = useMemo(() => makeClassification2D(dataset, { n: 400, noise: 0.15, seed: 13 }), [dataset]);
  const dists = useMemo(() => METRICS.map((m) => makeDist(m, scale, train)), [scale, train]);
  const probs = useMemo(() => dists.map((d) => test.map((q) => knnProb(train, d, k, q.x, q.y))), [dists, test, train, k]);
  const y = test.map((p) => p.label);
  const values = probs.map((p) => {
    const m = binaryMetrics(confusion(y, p, 0.5));
    return [m.accuracy, m.f1, auc(y, p), logLoss(y, p), brier(y, p)];
  });
  const rows = METRICS.map((m, i) => ({ id: m, label: NAMES[m], color: colors[i] }));
  const selDist = dists[METRICS.indexOf(sel)];

  return (
    <LabFrame title="Same neighbours rule, five notions of near" subtitle="k-nearest-neighbour voting with each distance metric, on the same training points.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Data" value={dataset} options={["moons", "circles", "xor", "blobs"] as Dataset2D[]} onChange={setDataset} format={(d) => DATASETS_2D[d]} />
            <Slider label="k =" value={k} min={1} max={25} step={2} onChange={setK} />
            <Slider label="Units of feature y ×" value={scale} min={0.2} max={6} step={0.2} onChange={setScale} format={(v) => v.toFixed(1)} />
          </fieldset>
          <div className="min-w-0">
            <PlaneView
              points={train.map((p) => ({ x: p.x, y: p.y, color: p.label === 1 ? palette.fwd : palette.bwd, r: 3 }))}
              shade={(x, yy) => {
                const p = knnProb(train, selDist, k, x, yy);
                return mix(palette.raised, p > 0.5 ? palette.fwd : palette.bwd, Math.abs(p - 0.5) * 2 * 0.3);
              }}
              resolution={48}
              contourResolution={70}
              contours={dists.map((d, i) => ({ f: (x: number, yy: number) => knnProb(train, d, k, x, yy), level: 0.5, color: colors[i], width: METRICS[i] === sel ? 3.25 : 1.3 }))}
              label={`kNN decision regions with ${NAMES[sel]} distance; every metric's boundary drawn`}
            />
            <div className="mt-3">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as DistId)} />
            </div>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">What the unit change does</h4>
            <Note>
              Multiplying feature y by {scale.toFixed(1)} changes nothing about the data, only the units. Distances that add raw coordinate differences now weigh y {scale.toFixed(1)}× as much as before, so
              different points become &ldquo;nearest&rdquo;. Mahalanobis divides by each feature&rsquo;s spread, so it gives the same answer in any units.
            </Note>
            <Note>Probabilities are smoothed vote shares, (votes + 1)/(k + 2). At k = 1 they can only be 1/3 or 2/3.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Distance"
          rows={rows}
          cols={[
            { id: "acc", label: "Test acc", better: "high", fmt: pct },
            { id: "f1", label: "F1", better: "high" },
            { id: "auc", label: "AUC", better: "high" },
            { id: "ll", label: "Log loss", better: "low" },
            { id: "br", label: "Brier", better: "low" },
          ]}
          values={values}
          selected={sel}
          onSelect={(id) => setSel(id as DistId)}
          caption="400 held-out points"
        />
      </div>
    </LabFrame>
  );
}
