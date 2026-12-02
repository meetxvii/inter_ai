/**
 * Gaussian Naive Bayes on 2-D points: per class a prior, and per feature a mean
 * and variance. "Shared" pools each feature's variance across classes, which
 * makes the boundary linear.
 */
import type { LabeledPoint } from "@/lib/datasets/classification2d";

export type VarianceMode = "per-class" | "shared";

export interface ClassStats {
  prior: number;
  mean: [number, number];
  variance: [number, number];
  n: number;
}

export interface NBModel {
  classes: [ClassStats, ClassStats];
}

export function fit(data: LabeledPoint[], mode: VarianceMode, smoothing: number): NBModel {
  const stats = ([0, 1] as const).map((c) => {
    const pts = data.filter((p) => p.label === c);
    const n = Math.max(1, pts.length);
    const mx = pts.reduce((s, p) => s + p.x, 0) / n;
    const my = pts.reduce((s, p) => s + p.y, 0) / n;
    const vx = pts.reduce((s, p) => s + (p.x - mx) ** 2, 0) / n;
    const vy = pts.reduce((s, p) => s + (p.y - my) ** 2, 0) / n;
    return { prior: pts.length / data.length, mean: [mx, my] as [number, number], variance: [vx, vy] as [number, number], n: pts.length };
  }) as [ClassStats, ClassStats];

  if (mode === "shared") {
    const total = stats[0].n + stats[1].n;
    const pooled: [number, number] = [0, 1].map((j) => (stats[0].n * stats[0].variance[j] + stats[1].n * stats[1].variance[j]) / total) as [number, number];
    stats.forEach((s) => (s.variance = [...pooled]));
  }
  // var_smoothing (as in scikit-learn): add a fraction of the largest variance to all of them.
  const eps = smoothing * Math.max(...stats.flatMap((s) => s.variance), 1e-12);
  stats.forEach((s) => (s.variance = [s.variance[0] + eps, s.variance[1] + eps]));
  return { classes: stats };
}

export function logJoint(s: ClassStats, x: number, y: number): number {
  let ll = Math.log(Math.max(s.prior, 1e-12));
  [x, y].forEach((v, j) => {
    ll += -0.5 * Math.log(2 * Math.PI * s.variance[j]) - ((v - s.mean[j]) ** 2) / (2 * s.variance[j]);
  });
  return ll;
}

/** P(class 1 | x, y) via a numerically stable softmax over the two log-joints. */
export function posterior(model: NBModel, x: number, y: number): number {
  const a = logJoint(model.classes[0], x, y);
  const b = logJoint(model.classes[1], x, y);
  return 1 / (1 + Math.exp(a - b));
}

export function accuracy(model: NBModel, data: LabeledPoint[]): number {
  return data.filter((p) => (posterior(model, p.x, p.y) >= 0.5 ? 1 : 0) === p.label).length / data.length;
}
