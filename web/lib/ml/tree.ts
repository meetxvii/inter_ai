/**
 * CART on 2-D points, shared by decision-tree, random-forest and gradient-boosting.
 *
 * - Classification targets are 0/1 and a node's value is P(class 1) in it.
 * - Regression ("mse") targets are real numbers and a node's value is their mean.
 * - Trees are immutable: growStep() returns a new tree with one more split, so
 *   a playground can step through growth and scrub back.
 */
import type { Rng } from "@/lib/engine/random";

/** "misclass" (1 − max p) exists to show why CART doesn't use it: it often sees no gain in useful splits. */
export type Criterion = "gini" | "entropy" | "misclass" | "mse";

export interface TreeOptions {
  criterion: Criterion;
  maxDepth: number;
  minLeaf: number;
  /** 1 → each split considers one random feature (random-forest style); 2 → both. */
  maxFeatures?: 1 | 2;
}

export interface XY {
  x: number;
  y: number;
}

export interface Split {
  feature: 0 | 1;
  threshold: number;
  left: number;
  right: number;
  gain: number;
}

export interface TreeNode {
  id: number;
  depth: number;
  /** Indices into the training points (may repeat under bootstrap). */
  samples: number[];
  value: number;
  impurity: number;
  split?: Split;
  /** True once we've decided this node stays a leaf. */
  final?: boolean;
}

export interface Tree {
  nodes: TreeNode[];
  options: TreeOptions;
}

export const featureOf = (p: XY, f: 0 | 1) => (f === 0 ? p.x : p.y);

export function impurity(criterion: Criterion, sum: number, sumSq: number, n: number): number {
  if (n === 0) return 0;
  const mean = sum / n;
  switch (criterion) {
    case "gini":
      return 2 * mean * (1 - mean);
    case "entropy": {
      const h = (q: number) => (q <= 0 ? 0 : -q * Math.log2(q));
      return h(mean) + h(1 - mean);
    }
    case "misclass":
      return Math.min(mean, 1 - mean);
    case "mse":
      return Math.max(0, sumSq / n - mean * mean);
  }
}

function makeNode(id: number, depth: number, samples: number[], targets: number[], criterion: Criterion): TreeNode {
  let sum = 0;
  let sumSq = 0;
  for (const i of samples) {
    sum += targets[i];
    sumSq += targets[i] * targets[i];
  }
  const n = samples.length;
  return { id, depth, samples, value: n ? sum / n : 0, impurity: impurity(criterion, sum, sumSq, n) };
}

/** Best axis-aligned split of `samples`, or null when nothing reduces impurity. */
export function bestSplit(
  points: XY[],
  targets: number[],
  samples: number[],
  options: TreeOptions,
  features: (0 | 1)[],
): { feature: 0 | 1; threshold: number; gain: number } | null {
  const n = samples.length;
  let total = 0;
  let totalSq = 0;
  for (const i of samples) {
    total += targets[i];
    totalSq += targets[i] * targets[i];
  }
  const parent = impurity(options.criterion, total, totalSq, n);
  let best: { feature: 0 | 1; threshold: number; gain: number } | null = null;

  for (const f of features) {
    const sorted = samples.slice().sort((a, b) => featureOf(points[a], f) - featureOf(points[b], f));
    let sumL = 0;
    let sqL = 0;
    for (let k = 0; k < n - 1; k++) {
      const t = targets[sorted[k]];
      sumL += t;
      sqL += t * t;
      const nL = k + 1;
      const nR = n - nL;
      if (nL < options.minLeaf || nR < options.minLeaf) continue;
      const v = featureOf(points[sorted[k]], f);
      const vNext = featureOf(points[sorted[k + 1]], f);
      if (vNext - v < 1e-12) continue;
      const child =
        (nL * impurity(options.criterion, sumL, sqL, nL) + nR * impurity(options.criterion, total - sumL, totalSq - sqL, nR)) / n;
      const gain = parent - child;
      if (gain > 1e-12 && (!best || gain > best.gain)) best = { feature: f, threshold: (v + vNext) / 2, gain };
    }
  }
  return best;
}

export function initTree(points: XY[], targets: number[], samples: number[], options: TreeOptions): Tree {
  return { nodes: [makeNode(0, 0, samples, targets, options.criterion)], options };
}

/** Index of the next node to expand (breadth-first), or -1 when the tree is fully grown. */
export function nextOpenNode(tree: Tree): number {
  return tree.nodes.findIndex((n) => !n.split && !n.final);
}

/** One split (or the decision not to split) of the next open node. Pure. */
export function growStep(tree: Tree, points: XY[], targets: number[], rng?: Rng): Tree {
  const idx = nextOpenNode(tree);
  if (idx < 0) return tree;
  const node = tree.nodes[idx];
  const { options } = tree;
  const nodes = tree.nodes.slice();

  const tooDeep = node.depth >= options.maxDepth;
  const tooSmall = node.samples.length < 2 * options.minLeaf;
  const pure = node.impurity < 1e-12;
  const features: (0 | 1)[] = options.maxFeatures === 1 ? [rng ? (rng.int(2) as 0 | 1) : 0] : [0, 1];
  const split = tooDeep || tooSmall || pure ? null : bestSplit(points, targets, node.samples, options, features);
  if (!split) {
    nodes[idx] = { ...node, final: true };
    return { ...tree, nodes };
  }

  const leftSamples = node.samples.filter((i) => featureOf(points[i], split.feature) <= split.threshold);
  const rightSamples = node.samples.filter((i) => featureOf(points[i], split.feature) > split.threshold);
  const left = makeNode(nodes.length, node.depth + 1, leftSamples, targets, options.criterion);
  const right = makeNode(nodes.length + 1, node.depth + 1, rightSamples, targets, options.criterion);
  nodes[idx] = { ...node, split: { ...split, left: left.id, right: right.id } };
  nodes.push(left, right);
  return { ...tree, nodes };
}

export function growFull(points: XY[], targets: number[], samples: number[], options: TreeOptions, rng?: Rng): Tree {
  let tree = initTree(points, targets, samples, options);
  while (nextOpenNode(tree) >= 0) tree = growStep(tree, points, targets, rng);
  return tree;
}

export function predictTree(tree: Tree, x: number, y: number): number {
  let node = tree.nodes[0];
  while (node.split) {
    const v = node.split.feature === 0 ? x : y;
    node = tree.nodes[v <= node.split.threshold ? node.split.left : node.split.right];
  }
  return node.value;
}

export function leafCount(tree: Tree): number {
  return tree.nodes.filter((n) => !n.split).length;
}

/** Split lines clipped to each node's region, for drawing partitions over a plot. */
export function splitSegments(tree: Tree, extent: [number, number, number, number]) {
  const segs: { x0: number; y0: number; x1: number; y1: number; depth: number; id: number }[] = [];
  const walk = (id: number, [x0, x1, y0, y1]: [number, number, number, number]) => {
    const node = tree.nodes[id];
    if (!node.split) return;
    const t = node.split.threshold;
    if (node.split.feature === 0) {
      segs.push({ x0: t, y0, x1: t, y1, depth: node.depth, id });
      walk(node.split.left, [x0, t, y0, y1]);
      walk(node.split.right, [t, x1, y0, y1]);
    } else {
      segs.push({ x0, y0: t, x1, y1: t, depth: node.depth, id });
      walk(node.split.left, [x0, x1, y0, t]);
      walk(node.split.right, [x0, x1, t, y1]);
    }
  };
  walk(0, extent);
  return segs;
}

/** For trees over 1-D data (feature 0 only): constant pieces [x0, x1] → value. */
export function leafIntervals(tree: Tree, x0: number, x1: number) {
  const out: { x0: number; x1: number; value: number }[] = [];
  const walk = (id: number, a: number, b: number) => {
    const node = tree.nodes[id];
    if (!node.split || node.split.feature !== 0) {
      out.push({ x0: a, x1: b, value: node.value });
      return;
    }
    walk(node.split.left, a, Math.min(b, node.split.threshold));
    walk(node.split.right, Math.max(a, node.split.threshold), b);
  };
  walk(0, x0, x1);
  return out;
}
