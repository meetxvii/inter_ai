/**
 * Random forest that adds one tree per step. Each tree: bootstrap sample (optional)
 * and a random feature per split (optional), grown with lib/ml/tree.ts.
 * Out-of-bag votes are accumulated per training point as trees are added.
 */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { growFull, predictTree, type Tree } from "@/lib/ml/tree";

export interface Params {
  dataset: Dataset2D;
  noise: number;
  seed: number;
  maxDepth: number;
  bootstrap: boolean;
  randomFeature: boolean;
}

export interface State {
  params: Params;
  train: LabeledPoint[];
  test: LabeledPoint[];
  trees: Tree[];
  rngState: number;
  oobSum: number[];
  oobCount: number[];
  testAcc: number;
  oobAcc: number | null;
  /** Test accuracy of one fully grown, unrandomised tree (reference line). */
  singleTreeAcc: number;
  trail: Trail<{ trees: number; test: number; oob: number | null }> | null;
}

export const MAX_TREES = 100;
export const DEFAULTS: Params = { dataset: "moons", noise: 0.3, seed: 17, maxDepth: 10, bootstrap: true, randomFeature: true };

export const forestProb = (trees: Tree[], x: number, y: number) =>
  trees.length ? trees.reduce((s, t) => s + predictTree(t, x, y), 0) / trees.length : 0.5;

const acc = (trees: Tree[], data: LabeledPoint[]) => data.filter((p) => (forestProb(trees, p.x, p.y) >= 0.5 ? 1 : 0) === p.label).length / data.length;

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed });
    const test = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed + 1000 });
    const targets = train.map((p) => p.label as number);
    const single = growFull(train, targets, train.map((_, i) => i), { criterion: "gini", maxDepth: params.maxDepth, minLeaf: 1 });
    return {
      params, train, test, trees: [], rngState: createRng(params.seed).state,
      oobSum: new Array(train.length).fill(0), oobCount: new Array(train.length).fill(0),
      testAcc: 0.5, oobAcc: null, singleTreeAcc: acc([single], test), trail: null,
    };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const n = s.train.length;
    const samples = s.params.bootstrap ? Array.from({ length: n }, () => rng.int(n)) : s.train.map((_, i) => i);
    const tree = growFull(s.train, s.train.map((p) => p.label as number), samples, {
      criterion: "gini", maxDepth: s.params.maxDepth, minLeaf: 1, maxFeatures: s.params.randomFeature ? 1 : 2,
    }, rng);
    const inBag = new Set(samples);
    const oobSum = s.oobSum.slice();
    const oobCount = s.oobCount.slice();
    s.train.forEach((p, i) => {
      if (!inBag.has(i)) {
        oobSum[i] += predictTree(tree, p.x, p.y);
        oobCount[i] += 1;
      }
    });
    const scored = s.train.map((p, i) => ({ p, i })).filter(({ i }) => oobCount[i] > 0);
    const oobAcc = scored.length ? scored.filter(({ p, i }) => (oobSum[i] / oobCount[i] >= 0.5 ? 1 : 0) === p.label).length / scored.length : null;
    const trees = [...s.trees, tree];
    const testAcc = acc(trees, s.test);
    return { ...s, trees, rngState: rng.state, oobSum, oobCount, testAcc, oobAcc, trail: pushTrail(s.trail, { trees: trees.length, test: testAcc, oob: oobAcc }) };
  },
  isDone: (s) => s.trees.length >= MAX_TREES,
};
