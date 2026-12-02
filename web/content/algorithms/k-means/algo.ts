/**
 * k-means (Lloyd's algorithm). One step is half an iteration: "assign" (every
 * point to its nearest centroid) or "update" (every centroid to its cluster mean).
 */
import { makeClusters, type ClusterDataset, type Point2 } from "@/lib/datasets/unlabeled2d";
import { createRng, type Rng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export type Init = "random" | "plusplus";

export interface Params {
  dataset: ClusterDataset;
  k: number;
  init: Init;
  seed: number;
}

export interface XY {
  x: number;
  y: number;
}

export interface State {
  params: Params;
  data: Point2[];
  centroids: XY[];
  /** -1 before the first assignment */
  assign: number[];
  phase: "init" | "assigned" | "updated";
  iteration: number;
  inertia: number;
  converged: boolean;
  /** Path of each centroid, one entry per update. */
  paths: XY[][];
  trail: Trail<{ iteration: number; inertia: number }> | null;
}

export const DEFAULTS: Params = { dataset: "blobs3", k: 3, init: "random", seed: 2 };

const d2 = (a: XY, b: XY) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

export function initialCentroids(data: Point2[], k: number, init: Init, rng: Rng): XY[] {
  if (init === "random") return rng.shuffle(data).slice(0, k).map((p) => ({ x: p.x, y: p.y }));
  const centres: XY[] = [data[rng.int(data.length)]];
  while (centres.length < k) {
    const dist = data.map((p) => Math.min(...centres.map((c) => d2(p, c))));
    const total = dist.reduce((a, b) => a + b, 0);
    let r = rng.next() * total;
    let idx = 0;
    while (idx < data.length - 1 && r > dist[idx]) r -= dist[idx++];
    centres.push(data[idx]);
  }
  return centres.map((c) => ({ x: c.x, y: c.y }));
}

export const nearestCentroid = (p: XY, centroids: XY[]) => {
  let best = 0;
  for (let j = 1; j < centroids.length; j++) if (d2(p, centroids[j]) < d2(p, centroids[best])) best = j;
  return best;
};

export const inertiaOf = (data: XY[], centroids: XY[], assign: number[]) =>
  data.reduce((s, p, i) => s + (assign[i] >= 0 ? d2(p, centroids[assign[i]]) : 0), 0);

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const data = makeClusters(params.dataset, { seed: 5 });
    const centroids = initialCentroids(data, params.k, params.init, createRng(params.seed));
    const assign = data.map(() => -1);
    return {
      params, data, centroids, assign, phase: "init", iteration: 0,
      inertia: data.reduce((s, p) => s + Math.min(...centroids.map((c) => d2(p, c))), 0),
      converged: false, paths: centroids.map((c) => [c]), trail: null,
    };
  },
  step(s) {
    if (s.phase === "assigned") {
      const centroids = s.centroids.map((c, j) => {
        const members = s.data.filter((_, i) => s.assign[i] === j);
        return members.length ? { x: members.reduce((a, p) => a + p.x, 0) / members.length, y: members.reduce((a, p) => a + p.y, 0) / members.length } : c;
      });
      const inertia = inertiaOf(s.data, centroids, s.assign);
      const iteration = s.iteration + 1;
      return {
        ...s, centroids, phase: "updated", iteration, inertia,
        paths: s.paths.map((path, j) => [...path, centroids[j]]),
        trail: pushTrail(s.trail, { iteration, inertia }),
      };
    }
    const assign = s.data.map((p) => nearestCentroid(p, s.centroids));
    const unchanged = s.phase === "updated" && assign.every((a, i) => a === s.assign[i]);
    const inertia = inertiaOf(s.data, s.centroids, assign);
    return {
      ...s, assign, phase: "assigned", inertia, converged: unchanged,
      trail: s.trail ?? pushTrail(null, { iteration: 0, inertia }),
    };
  },
  isDone: (s) => s.converged,
};

/** Run to convergence (for the elbow chart). */
export function runToEnd(params: Params): State {
  let s = algo.init(params);
  for (let i = 0; i < 400 && !algo.isDone!(s); i++) s = algo.step(s);
  return s;
}
