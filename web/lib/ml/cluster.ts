/**
 * Lloyd-style clustering under two objectives, for the k-means loss lab:
 * k-means (squared L2 → mean centres) and k-medians (L1 → coordinate-wise median centres).
 */
import { createRng } from "@/lib/engine/random";
import { median, type Pt } from "./losses";

export type ClusterObjective = "kmeans" | "kmedians";

const dist = (o: ClusterObjective, a: Pt, b: Pt) => (o === "kmeans" ? (a.x - b.x) ** 2 + (a.y - b.y) ** 2 : Math.abs(a.x - b.x) + Math.abs(a.y - b.y));

export interface Clustering {
  centers: Pt[];
  labels: number[];
  /** Objective value: Σ squared L2 (k-means) or Σ L1 (k-medians) to the assigned centre. */
  cost: number;
}

function runOnce(points: Pt[], k: number, o: ClusterObjective, seed: number): Clustering {
  const rng = createRng(seed);
  // k-means++-style seeding under the same distance
  const centers: Pt[] = [points[rng.int(points.length)]];
  while (centers.length < k) {
    const d = points.map((p) => Math.min(...centers.map((c) => dist(o, p, c))));
    let r = rng.next() * d.reduce((a, b) => a + b, 0);
    let i = 0;
    while (i < points.length - 1 && r > d[i]) r -= d[i++];
    centers.push(points[i]);
  }
  let labels = points.map(() => 0);
  for (let it = 0; it < 100; it++) {
    const next = points.map((p) => {
      let best = 0;
      for (let j = 1; j < k; j++) if (dist(o, p, centers[j]) < dist(o, p, centers[best])) best = j;
      return best;
    });
    const changed = next.some((l, i) => l !== labels[i]) || it === 0;
    labels = next;
    for (let j = 0; j < k; j++) {
      const m = points.filter((_, i) => labels[i] === j);
      if (!m.length) continue;
      centers[j] =
        o === "kmeans"
          ? { x: m.reduce((a, p) => a + p.x, 0) / m.length, y: m.reduce((a, p) => a + p.y, 0) / m.length }
          : { x: median(m.map((p) => p.x)), y: median(m.map((p) => p.y)) };
    }
    if (!changed) break;
  }
  const cost = points.reduce((s, p, i) => s + dist(o, p, centers[labels[i]]), 0);
  return { centers: centers.map((c) => ({ x: c.x, y: c.y })), labels, cost };
}

/** Best of `restarts` seeded runs (like scikit-learn's n_init). */
export function cluster(points: Pt[], k: number, o: ClusterObjective, restarts = 4, seed = 1): Clustering {
  let best: Clustering | null = null;
  for (let r = 0; r < restarts; r++) {
    const c = runOnce(points, k, o, seed + 97 * r);
    if (!best || c.cost < best.cost) best = c;
  }
  return best!;
}

/** Adjusted Rand index between two labelings (1 = identical partitions, ~0 = chance). */
export function adjustedRand(a: number[], b: number[]): number {
  const n = a.length;
  const key = (x: number, y: number) => `${x},${y}`;
  const nij = new Map<string, number>();
  const ai = new Map<number, number>();
  const bj = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    nij.set(key(a[i], b[i]), (nij.get(key(a[i], b[i])) ?? 0) + 1);
    ai.set(a[i], (ai.get(a[i]) ?? 0) + 1);
    bj.set(b[i], (bj.get(b[i]) ?? 0) + 1);
  }
  const c2 = (m: number) => (m * (m - 1)) / 2;
  const sumIJ = [...nij.values()].reduce((s, v) => s + c2(v), 0);
  const sumA = [...ai.values()].reduce((s, v) => s + c2(v), 0);
  const sumB = [...bj.values()].reduce((s, v) => s + c2(v), 0);
  const expected = (sumA * sumB) / c2(n);
  const max = (sumA + sumB) / 2;
  return max === expected ? 1 : (sumIJ - expected) / (max - expected);
}
