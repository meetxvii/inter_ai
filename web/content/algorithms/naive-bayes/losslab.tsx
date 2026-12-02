"use client";

import { useMemo, useState } from "react";
import { BinaryMetricsPanel } from "@/components/losslab/BinaryMetricsPanel";
import { LabFrame } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { makeClassification2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { dot, fitLinear, marginLossGrad, sigmoid } from "@/lib/ml/losses";

/** Feature vector with `copies` copies of x: redundant evidence NB will treat as independent. */
const feats = (p: { x: number; y: number }, copies: number) => [...Array.from({ length: copies }, () => p.x), p.y];

/** Gaussian NB log-odds log p(1|x) − log p(0|x) over arbitrary features. */
export function fitGnb(train: LabeledPoint[], copies: number, shared: boolean) {
  const stats = ([0, 1] as const).map((c) => {
    const X = train.filter((p) => p.label === c).map((p) => feats(p, copies));
    const n = X.length;
    const mean = X[0].map((_, j) => X.reduce((s, r) => s + r[j], 0) / n);
    const v = X[0].map((_, j) => X.reduce((s, r) => s + (r[j] - mean[j]) ** 2, 0) / n);
    return { prior: n / train.length, mean, v, n };
  });
  if (shared) {
    const pooled = stats[0].v.map((_, j) => (stats[0].n * stats[0].v[j] + stats[1].n * stats[1].v[j]) / train.length);
    stats.forEach((s) => (s.v = pooled.slice()));
  }
  const lj = (s: (typeof stats)[number], f: number[]) => f.reduce((acc, x, j) => acc - 0.5 * Math.log(2 * Math.PI * s.v[j]) - ((x - s.mean[j]) ** 2) / (2 * s.v[j]), Math.log(s.prior));
  return (p: { x: number; y: number }) => {
    const f = feats(p, copies);
    return lj(stats[1], f) - lj(stats[0], f);
  };
}

/** Logistic regression on a 1-D or n-D feature map, trained by log loss. */
export function fitLogistic(train: LabeledPoint[], phi: (p: LabeledPoint) => number[]) {
  const X = train.map((p) => [...phi(p), 1]);
  const ys = train.map((p) => (p.label === 1 ? 1 : -1));
  const w = fitLinear(X, (f, i) => marginLossGrad("logistic", ys[i] * f) * ys[i], { epochs: 600, lr: 0.05, l2: 1e-4 });
  return (p: { x: number; y: number }) => dot(w, [...phi(p as LabeledPoint), 1]);
}

export default function LossLab() {
  const [copies, setCopies] = useState(1);
  const train = useMemo(() => makeClassification2D("blobs", { n: 300, noise: 0.3, seed: 8 }), []);
  const test = useMemo(() => makeClassification2D("blobs", { n: 800, noise: 0.3, seed: 31 }), []);
  const models = useMemo(() => {
    const nb = fitGnb(train, copies, false);
    const nbShared = fitGnb(train, copies, true);
    const platt = fitLogistic(train, (p) => [nb(p)]);
    const lr = fitLogistic(train, (p) => feats(p, copies));
    return [
      { id: "nb", label: "Gaussian NB", p: test.map((q) => sigmoid(nb(q))) },
      { id: "nbs", label: "NB, shared variance", p: test.map((q) => sigmoid(nbShared(q))) },
      { id: "platt", label: "NB + Platt scaling", p: test.map((q) => sigmoid(platt(q))) },
      { id: "lr", label: "Logistic regression", p: test.map((q) => sigmoid(lr(q))) },
    ];
  }, [train, test, copies]);

  return (
    <LabFrame title="Generative vs discriminative, judged on probabilities" subtitle="Naive Bayes (joint likelihood) and logistic regression (conditional likelihood) on the same overlapping blobs, with redundant copies of one feature.">
      <div className="flex flex-col gap-4">
        <div className="max-w-xs">
          <Slider label="Copies of feature x" value={copies} min={1} max={6} step={1} onChange={setCopies} />
        </div>
        <BinaryMetricsPanel models={models} y={test.map((p) => p.label)} />
        <Note>Copies of x add no information, but naive Bayes multiplies their likelihoods as if they were independent witnesses. Logistic regression just splits one weight across the copies.</Note>
      </div>
    </LabFrame>
  );
}
