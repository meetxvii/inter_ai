/**
 * A deliberately over-sized net on a small noisy dataset, with optional L2,
 * dropout and early stopping. One step = one full-batch Adam update.
 */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { adamInit, adamStep, backward, forward, makeNet, output, zeroGrads, type AdamState, type Net } from "@/lib/ml/net";

export interface Params {
  dataset: Dataset2D;
  noise: number;
  seed: number;
  l2: number;
  dropout: number;
  earlyStopping: boolean;
}

export interface State {
  params: Params;
  train: LabeledPoint[];
  test: LabeledPoint[];
  net: Net;
  adam: AdamState;
  step: number;
  rngState: number;
  trainLoss: number;
  testLoss: number;
  best: { step: number; testLoss: number; net: Net };
  stopped: boolean;
  trail: Trail<{ step: number; train: number; test: number }>;
}

export const MAX_STEPS = 1500;
export const PATIENCE = 150;
export const LR = 0.01;
export const DEFAULTS: Params = { dataset: "moons", noise: 0.3, seed: 4, l2: 0, dropout: 0, earlyStopping: false };

const EPS = 1e-7;
export const prob = (net: Net, x: number, y: number) => output(forward(net, [x, y]))[0];

export function bceLoss(net: Net, data: LabeledPoint[]): number {
  let s = 0;
  for (const p of data) {
    const q = Math.min(Math.max(prob(net, p.x, p.y), EPS), 1 - EPS);
    s -= p.label * Math.log(q) + (1 - p.label) * Math.log(1 - q);
  }
  return s / data.length;
}

export const accuracy = (net: Net, data: LabeledPoint[]) => data.filter((p) => (prob(net, p.x, p.y) >= 0.5 ? 1 : 0) === p.label).length / data.length;

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeClassification2D(params.dataset, { n: 40, noise: params.noise, seed: params.seed });
    const test = makeClassification2D(params.dataset, { n: 300, noise: params.noise, seed: params.seed + 1000 });
    const rng = createRng(params.seed);
    const net = makeNet([2, 32, 32, 1], ["relu", "relu", "sigmoid"], rng);
    const trainLoss = bceLoss(net, train);
    const testLoss = bceLoss(net, test);
    return {
      params, train, test, net, adam: adamInit(net), step: 0, rngState: rng.state, trainLoss, testLoss,
      best: { step: 0, testLoss, net }, stopped: false, trail: pushTrail(null, { step: 0, train: trainLoss, test: testLoss }),
    };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const keep = 1 - s.params.dropout;
    const g = zeroGrads(s.net);
    for (const p of s.train) {
      const masks = s.params.dropout > 0 ? [Array.from({ length: 32 }, () => (rng.next() < keep ? 1 / keep : 0)), Array.from({ length: 32 }, () => (rng.next() < keep ? 1 / keep : 0)), null] : undefined;
      const c = forward(s.net, [p.x, p.y], masks);
      // sigmoid output + BCE: dL/dz = p − y; backward() multiplies by σ' so pass (p − y)/σ'
      const q = output(c)[0];
      backward(s.net, c, [(q - p.label) / Math.max(q * (1 - q), 1e-7)], g);
    }
    const { net, adam } = adamStep(s.net, g, s.adam, LR, s.train.length, s.params.l2);
    const step = s.step + 1;
    const trainLoss = bceLoss(net, s.train);
    const testLoss = bceLoss(net, s.test);
    const best = testLoss < s.best.testLoss ? { step, testLoss, net } : s.best;
    const stopped = s.params.earlyStopping && step - best.step >= PATIENCE;
    return { ...s, net, adam, step, rngState: rng.state, trainLoss, testLoss, best, stopped, trail: pushTrail(s.trail, { step, train: trainLoss, test: testLoss }) };
  },
  isDone: (s) => s.stopped || s.step >= MAX_STEPS,
};
