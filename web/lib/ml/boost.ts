/**
 * Gradient boosting for 1-D regression under any loss (Friedman 2001): each round fits a
 * regression tree to the pseudo-residuals −∂L/∂ŷ, then sets each leaf's value by a
 * loss-specific line search (mean, median, quantile, Huber's M-step, Newton for log-cosh).
 */
import type { Point1D } from "@/lib/datasets/regression1d";
import { median, quantile, regLossGrad, type RegLossId, type RegLossOpts } from "./losses";
import { growFull, predictTree, type Tree } from "./tree";

export interface BoostOptions {
  rounds?: number;
  lr?: number;
  depth?: number;
}

/** Best constant for a set of residuals under the loss (also used for F₀). */
export function leafValue(loss: RegLossId, e: number[], o: RegLossOpts): number {
  if (e.length === 0) return 0;
  switch (loss) {
    case "mse":
      return e.reduce((a, b) => a + b, 0) / e.length;
    case "mae":
    case "epsilon":
      return median(e);
    case "quantile":
      return quantile(e, o.tau ?? 0.5);
    case "huber": {
      const d = o.delta ?? 1;
      const m = median(e);
      return m + e.reduce((s, v) => s + Math.max(-d, Math.min(d, v - m)), 0) / e.length;
    }
    case "logcosh": {
      // one Newton step from 0: Σ tanh(e) / Σ sech²(e)
      const g = e.reduce((s, v) => s + Math.tanh(v), 0);
      const h = e.reduce((s, v) => s + 1 / Math.cosh(v) ** 2, 0);
      return h > 1e-9 ? g / h : 0;
    }
  }
}

export function boostRegression(pts: Point1D[], loss: RegLossId, o: RegLossOpts, { rounds = 120, lr = 0.15, depth = 2 }: BoostOptions = {}) {
  const xy = pts.map((p) => ({ x: p.x, y: 0 }));
  const samples = pts.map((_, i) => i);
  const f0 = leafValue(loss, pts.map((p) => p.y), o);
  const F = pts.map(() => f0);
  const trees: Tree[] = [];
  for (let r = 0; r < rounds; r++) {
    const e = pts.map((p, i) => p.y - F[i]);
    const pseudo = e.map((v) => -regLossGrad(loss, v, o));
    const grown = growFull(xy, pseudo, samples, { criterion: "mse", maxDepth: depth, minLeaf: 3 });
    const nodes = grown.nodes.map((n) => (n.split ? n : { ...n, value: leafValue(loss, n.samples.map((i) => e[i]), o) }));
    const tree = { ...grown, nodes };
    trees.push(tree);
    for (let i = 0; i < pts.length; i++) F[i] += lr * predictTree(tree, pts[i].x, 0);
  }
  return (x: number) => trees.reduce((s, t) => s + lr * predictTree(t, x, 0), f0);
}
