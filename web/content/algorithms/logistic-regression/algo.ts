/**
 * Logistic regression by full-batch gradient descent on the shared 2-D datasets.
 * Features: raw [1, x, y] or quadratic [1, x, y, x², y², xy]. One step = one gradient step.
 */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { pushTrail, shouldRecord, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export type Features = "raw" | "quadratic";

export interface Params {
  dataset: Dataset2D;
  noise: number;
  seed: number;
  features: Features;
  l2: number;
  lr: number;
}

export interface State {
  params: Params;
  train: LabeledPoint[];
  test: LabeledPoint[];
  w: number[];
  step: number;
  trainLoss: number;
  testLoss: number;
  trainAcc: number;
  testAcc: number;
  trail: Trail<{ step: number; train: number; test: number }>;
}

export const FEATURE_NAMES: Record<Features, string[]> = {
  raw: ["bias", "x", "y"],
  quadratic: ["bias", "x", "y", "x²", "y²", "xy"],
};

export const DEFAULTS: Params = { dataset: "blobs", noise: 0.08, seed: 5, features: "raw", l2: 0, lr: 1 };

export const phi = (x: number, y: number, f: Features) => (f === "raw" ? [1, x, y] : [1, x, y, x * x, y * y, x * y]);
export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export function prob(w: number[], x: number, y: number, f: Features): number {
  const v = phi(x, y, f);
  let z = 0;
  for (let k = 0; k < w.length; k++) z += w[k] * v[k];
  return sigmoid(z);
}

const EPS = 1e-9;
export function lossAndGrad(w: number[], data: LabeledPoint[], f: Features, l2: number) {
  const grad = new Array(w.length).fill(0);
  let loss = 0;
  for (const p of data) {
    const v = phi(p.x, p.y, f);
    const q = prob(w, p.x, p.y, f);
    loss -= p.label * Math.log(q + EPS) + (1 - p.label) * Math.log(1 - q + EPS);
    for (let k = 0; k < w.length; k++) grad[k] += (q - p.label) * v[k];
  }
  const n = data.length;
  let penalty = 0;
  for (let k = 1; k < w.length; k++) {
    grad[k] = grad[k] / n + l2 * w[k];
    penalty += w[k] * w[k];
  }
  grad[0] /= n;
  return { loss: loss / n + (l2 / 2) * penalty, grad };
}

export function evaluate(w: number[], data: LabeledPoint[], f: Features) {
  let loss = 0;
  let correct = 0;
  for (const p of data) {
    const q = prob(w, p.x, p.y, f);
    loss -= p.label * Math.log(q + EPS) + (1 - p.label) * Math.log(1 - q + EPS);
    if ((q >= 0.5 ? 1 : 0) === p.label) correct++;
  }
  return { loss: loss / data.length, acc: correct / data.length };
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed });
    const test = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed + 1000 });
    const w = new Array(FEATURE_NAMES[params.features].length).fill(0);
    const tr = evaluate(w, train, params.features);
    const te = evaluate(w, test, params.features);
    return {
      params, train, test, w, step: 0,
      trainLoss: tr.loss, testLoss: te.loss, trainAcc: tr.acc, testAcc: te.acc,
      trail: pushTrail(null, { step: 0, train: tr.loss, test: te.loss }),
    };
  },
  step(s) {
    const { grad } = lossAndGrad(s.w, s.train, s.params.features, s.params.l2);
    const w = s.w.map((v, k) => v - s.params.lr * grad[k]);
    const tr = evaluate(w, s.train, s.params.features);
    const te = evaluate(w, s.test, s.params.features);
    const step = s.step + 1;
    return {
      ...s, w, step,
      trainLoss: tr.loss, testLoss: te.loss, trainAcc: tr.acc, testAcc: te.acc,
      trail: shouldRecord(step) ? pushTrail(s.trail, { step, train: tr.loss, test: te.loss }) : s.trail,
    };
  },
  isDone: (s) => !Number.isFinite(s.trainLoss),
};
