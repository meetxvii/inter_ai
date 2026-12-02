/**
 * Train the same model under different margin losses (binary classification), for the
 * loss labs. Labels are {0, 1} in the data and mapped to y ∈ {−1, +1} for the margin.
 */
import { createRng } from "@/lib/engine/random";
import type { LabeledPoint } from "@/lib/datasets/classification2d";
import { adamInit, adamStep, backward, forward, makeNet, output, zeroGrads, type Act } from "./net";
import { dot, fitLinear, marginLossGrad, type MarginLossId } from "./losses";

export type FeatureMap = "linear" | "poly2" | "poly3";

export function features(map: FeatureMap, x: number, y: number): number[] {
  switch (map) {
    case "linear":
      return [x, y, 1];
    case "poly2":
      return [x, y, x * x, y * y, x * y, 1];
    case "poly3":
      return [x, y, x * x, y * y, x * y, x * x * x, y * y * y, x * x * y, x * y * y, 1];
  }
}

export type Scorer = (x: number, y: number) => number;

const pm = (l: 0 | 1) => (l === 1 ? 1 : -1);

export interface MarginFitOptions {
  l2?: number;
  epochs?: number;
  lr?: number;
  gamma?: number;
  /** Per-class weight for class 1 (class 0 weighs 1). */
  posWeight?: number;
}

/** Linear-in-features model f(x) = w·φ(x) trained by full-batch Adam on a margin loss. */
export function fitMarginLinear(points: LabeledPoint[], loss: MarginLossId, map: FeatureMap, o: MarginFitOptions = {}): { score: Scorer; w: number[] } {
  const X = points.map((p) => features(map, p.x, p.y));
  const ys = points.map((p) => pm(p.label));
  const sw = o.posWeight ? points.map((p) => (p.label === 1 ? o.posWeight! : 1)) : undefined;
  const w = fitLinear(X, (f, i) => marginLossGrad(loss, ys[i] * f, o.gamma ?? 2) * ys[i], {
    epochs: o.epochs ?? 500,
    lr: o.lr ?? 0.08,
    l2: o.l2 ?? 0,
    sampleWeight: sw,
  });
  return { w, score: (x, y) => dot(w, features(map, x, y)) };
}

/** Small tanh MLP (2 → h → h → 1, linear output score) trained by full-batch Adam on a margin loss. */
export function fitMarginMlp(
  points: LabeledPoint[],
  loss: MarginLossId,
  {
    hidden = 8,
    epochs = 250,
    lr = 0.03,
    l2 = 0,
    seed = 7,
    gamma = 2,
    act = "tanh" as Act,
  }: MarginFitOptions & { hidden?: number; seed?: number; act?: Act } = {},
): { score: Scorer; curve: number[] } {
  let net = makeNet([2, hidden, hidden, 1], [act, act, "linear"], createRng(seed));
  let adam = adamInit(net);
  const curve: number[] = [];
  for (let e = 0; e < epochs; e++) {
    const g = zeroGrads(net);
    let correct = 0;
    for (const p of points) {
      const c = forward(net, [p.x, p.y]);
      const f = output(c)[0];
      const y = pm(p.label);
      if (y * f > 0) correct++;
      backward(net, c, [marginLossGrad(loss, y * f, gamma) * y], g);
    }
    curve.push(correct / points.length);
    ({ net, adam } = adamStep(net, g, adam, lr, points.length, l2));
  }
  const final = net;
  return { curve, score: (x, y) => output(forward(final, [x, y]))[0] };
}

/** Labelled outliers: class-1 points planted deep inside class-0 territory (bottom-left). */
export function classOutliers(count: number): LabeledPoint[] {
  const spots = [
    [-1.25, -1.1],
    [-1.05, -1.3],
    [-1.3, -1.35],
    [-0.95, -1.15],
    [-1.2, -0.9],
    [-1.4, -1.2],
  ];
  return spots.slice(0, count).map(([x, y]) => ({ x, y, label: 1 as const }));
}

/** Keep only `keep` (0–1) of the class-1 points, deterministically. */
export function imbalance(points: LabeledPoint[], keep: number): LabeledPoint[] {
  if (keep >= 1) return points;
  let seen = 0;
  let kept = 0;
  return points.filter((p) => {
    if (p.label === 0) return true;
    seen++;
    if (kept < Math.round(seen * keep)) {
      kept++;
      return true;
    }
    return false;
  });
}
