/**
 * Decision tree that grows one split per step (breadth-first), on top of the
 * shared CART library in lib/ml/tree.ts.
 */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import type { StepAlgorithm } from "@/lib/engine/types";
import { growStep, initTree, nextOpenNode, predictTree, type Criterion, type Tree } from "@/lib/ml/tree";

export interface Params {
  dataset: Dataset2D;
  noise: number;
  seed: number;
  maxDepth: number;
  minLeaf: number;
  criterion: Exclude<Criterion, "mse">;
}

export interface State {
  params: Params;
  train: LabeledPoint[];
  test: LabeledPoint[];
  tree: Tree;
  step: number;
  /** id of the node split in the latest step, if any */
  lastSplit: number | null;
}

export const DEFAULTS: Params = { dataset: "circles", noise: 0.1, seed: 13, maxDepth: 6, minLeaf: 3, criterion: "gini" };

export const targetsOf = (data: LabeledPoint[]) => data.map((p) => p.label as number);

export function accuracy(tree: Tree, data: LabeledPoint[]): number {
  return data.filter((p) => (predictTree(tree, p.x, p.y) >= 0.5 ? 1 : 0) === p.label).length / data.length;
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed });
    const test = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed + 1000 });
    const tree = initTree(train, targetsOf(train), train.map((_, i) => i), {
      criterion: params.criterion,
      maxDepth: params.maxDepth,
      minLeaf: params.minLeaf,
    });
    return { params, train, test, tree, step: 0, lastSplit: null };
  },
  step(s) {
    // Skip "stays a leaf" decisions so every visible step adds a split.
    let tree = s.tree;
    while (nextOpenNode(tree) >= 0) {
      const id = nextOpenNode(tree);
      tree = growStep(tree, s.train, targetsOf(s.train));
      if (tree.nodes[id].split) return { ...s, tree, step: s.step + 1, lastSplit: id };
    }
    return { ...s, tree, lastSplit: null };
  },
  isDone: (s) => nextOpenNode(s.tree) < 0,
};
