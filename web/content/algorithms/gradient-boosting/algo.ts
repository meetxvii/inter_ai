/**
 * Gradient boosting for 1-D regression with squared error: F₀ = mean(y), then
 * each step fits a small regression tree to the residuals and adds η × tree.
 */
import { makeRegression1D, type Dataset1D, type Point1D } from "@/lib/datasets/regression1d";
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { growFull, predictTree, type Tree } from "@/lib/ml/tree";

export interface Params {
  dataset: Dataset1D;
  noise: number;
  seed: number;
  lr: number;
  depth: number;
  subsample: number;
}

export interface State {
  params: Params;
  train: Point1D[];
  test: Point1D[];
  f0: number;
  trees: Tree[];
  /** Current predictions on the training points. */
  trainPred: number[];
  /** Residuals the newest tree was fitted to. */
  lastResiduals: number[] | null;
  rngState: number;
  trainMse: number;
  testMse: number;
  trail: Trail<{ trees: number; train: number; test: number }>;
}

export const MAX_TREES = 200;
export const DEFAULTS: Params = { dataset: "sine", noise: 0.15, seed: 19, lr: 0.1, depth: 1, subsample: 1 };

const asXY = (pts: Point1D[]) => pts.map((p) => ({ x: p.x, y: 0 }));

export function ensemblePredict(s: Pick<State, "f0" | "trees" | "params">, x: number): number {
  let f = s.f0;
  for (const t of s.trees) f += s.params.lr * predictTree(t, x, 0);
  return f;
}

const mse = (pred: number[], data: Point1D[]) => pred.reduce((sum, p, i) => sum + (p - data[i].y) ** 2, 0) / data.length;

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeRegression1D(params.dataset, { n: 80, noise: params.noise, seed: params.seed });
    const test = makeRegression1D(params.dataset, { n: 80, noise: params.noise, seed: params.seed + 1000 });
    const f0 = train.reduce((s, p) => s + p.y, 0) / train.length;
    const trainPred = train.map(() => f0);
    const trainMse = mse(trainPred, train);
    const testMse = mse(test.map(() => f0), test);
    return {
      params, train, test, f0, trees: [], trainPred, lastResiduals: null,
      rngState: createRng(params.seed).state, trainMse, testMse,
      trail: pushTrail(null, { trees: 0, train: trainMse, test: testMse }),
    };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const residuals = s.train.map((p, i) => p.y - s.trainPred[i]);
    const n = s.train.length;
    const samples = s.params.subsample < 1 ? rng.shuffle(s.train.map((_, i) => i)).slice(0, Math.round(n * s.params.subsample)) : s.train.map((_, i) => i);
    const tree = growFull(asXY(s.train), residuals, samples, { criterion: "mse", maxDepth: s.params.depth, minLeaf: 2 });
    const trees = [...s.trees, tree];
    const trainPred = s.trainPred.map((f, i) => f + s.params.lr * predictTree(tree, s.train[i].x, 0));
    const next = { ...s, trees };
    const testMse = mse(s.test.map((p) => ensemblePredict(next, p.x)), s.test);
    const trainMse = mse(trainPred, s.train);
    return {
      ...next, trainPred, lastResiduals: residuals, rngState: rng.state, trainMse, testMse,
      trail: pushTrail(s.trail, { trees: trees.length, train: trainMse, test: testMse }),
    };
  },
  isDone: (s) => s.trees.length >= MAX_TREES,
};
