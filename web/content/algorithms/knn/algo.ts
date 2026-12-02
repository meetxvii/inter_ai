/**
 * k-nearest neighbours on 2-D points. No training: every prediction scans the
 * training set, keeping the k smallest distances with an insertion buffer.
 */
import type { LabeledPoint } from "@/lib/datasets/classification2d";

export type Metric = "euclidean" | "manhattan";
export type Weighting = "uniform" | "distance";

export interface KnnOptions {
  k: number;
  metric: Metric;
  weighting: Weighting;
}

export function distance(ax: number, ay: number, bx: number, by: number, metric: Metric): number {
  const dx = ax - bx;
  const dy = ay - by;
  return metric === "euclidean" ? Math.hypot(dx, dy) : Math.abs(dx) + Math.abs(dy);
}

/** Indices of the k nearest training points, nearest first. `skip` excludes one index (leave-one-out). */
export function nearest(train: LabeledPoint[], x: number, y: number, k: number, metric: Metric, skip = -1): { index: number; d: number }[] {
  const best: { index: number; d: number }[] = [];
  for (let i = 0; i < train.length; i++) {
    if (i === skip) continue;
    const d = distance(x, y, train[i].x, train[i].y, metric);
    if (best.length < k || d < best[best.length - 1].d) {
      let j = Math.min(best.length, k - 1);
      if (best.length < k) best.push({ index: i, d });
      while (j > 0 && best[j - 1].d > d) {
        best[j] = best[j - 1];
        j--;
      }
      best[j] = { index: i, d };
    }
  }
  return best;
}

/** P(class 1) from the (weighted) vote of the k nearest neighbours. */
export function knnProb(train: LabeledPoint[], x: number, y: number, o: KnnOptions) {
  const neighbours = nearest(train, x, y, o.k, o.metric);
  let num = 0;
  let den = 0;
  for (const nb of neighbours) {
    const w = o.weighting === "uniform" ? 1 : 1 / (nb.d + 1e-6);
    num += w * train[nb.index].label;
    den += w;
  }
  return { p: den > 0 ? num / den : 0.5, neighbours };
}

export function accuracy(train: LabeledPoint[], data: LabeledPoint[], o: KnnOptions): number {
  let correct = 0;
  for (const p of data) if ((knnProb(train, p.x, p.y, o).p >= 0.5 ? 1 : 0) === p.label) correct++;
  return correct / data.length;
}
