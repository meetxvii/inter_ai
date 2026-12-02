/**
 * Diffusion on 2-D points with the exact (optimal) denoiser for the training set:
 * E[x₀ | x_t] = Σ softmax(−‖x_t − √ᾱ_t x₀ᵢ‖² / (2(1 − ᾱ_t)·s)) x₀ᵢ, with smoothing s ≥ 1.
 * One step = one reverse (denoising) step for every sample.
 */
import { makeClassification2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import type { StepAlgorithm } from "@/lib/engine/types";

export const T = 100;
// Start tiny (1e-4) so the last denoising step is finer than the gap between training points.
export const BETAS = Array.from({ length: T }, (_, t) => 1e-4 + ((0.12 - 1e-4) * t) / (T - 1));
export const ALPHA_BAR = BETAS.reduce<number[]>((acc, b) => [...acc, (acc.length ? acc[acc.length - 1] : 1) * (1 - b)], []);

export type XY = [number, number];

export function trainingData(dataset: Dataset2D): XY[] {
  return makeClassification2D(dataset, { n: 160, noise: 0.02, seed: 4 }).map((p) => [p.x, p.y]);
}

/** Forward process: x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε. */
export function noised(data: XY[], t: number, seed: number): XY[] {
  const rng = createRng(seed);
  const a = ALPHA_BAR[t];
  return data.map(([x, y]) => [Math.sqrt(a) * x + Math.sqrt(1 - a) * rng.normal(), Math.sqrt(a) * y + Math.sqrt(1 - a) * rng.normal()]);
}

export function denoise(data: XY[], x: XY, t: number, smoothing: number): XY {
  const a = ALPHA_BAR[t];
  const sa = Math.sqrt(a);
  const denom = 2 * (1 - a) * smoothing;
  let max = -Infinity;
  const logits = data.map(([dx, dy]) => {
    const l = -((x[0] - sa * dx) ** 2 + (x[1] - sa * dy) ** 2) / denom;
    if (l > max) max = l;
    return l;
  });
  let z = 0, mx = 0, my = 0;
  logits.forEach((l, i) => {
    const w = Math.exp(l - max);
    z += w;
    mx += w * data[i][0];
    my += w * data[i][1];
  });
  return [mx / z, my / z];
}

export interface Params {
  dataset: Dataset2D;
  sampler: "ddpm" | "ddim";
  smoothing: number;
  seed: number;
}

export interface State {
  params: Params;
  data: XY[];
  t: number;
  samples: XY[];
  /** first 24 samples' paths, for drawing */
  trails: XY[][];
  rngState: number;
}

export const N_SAMPLES = 300;
export const DEFAULTS: Params = { dataset: "moons", sampler: "ddim", smoothing: 1, seed: 1 };

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const rng = createRng(params.seed);
    const samples: XY[] = Array.from({ length: N_SAMPLES }, () => [rng.normal(), rng.normal()]);
    return { params, data: trainingData(params.dataset), t: T - 1, samples, trails: samples.slice(0, 24).map((s) => [s]), rngState: rng.state };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const t = s.t;
    const samples = s.samples.map((x): XY => {
      const x0 = denoise(s.data, x, t, s.params.smoothing);
      if (t === 0) return x0;
      const a = ALPHA_BAR[t];
      const aPrev = ALPHA_BAR[t - 1];
      if (s.params.sampler === "ddim") {
        const ex = (x[0] - Math.sqrt(a) * x0[0]) / Math.sqrt(1 - a);
        const ey = (x[1] - Math.sqrt(a) * x0[1]) / Math.sqrt(1 - a);
        return [Math.sqrt(aPrev) * x0[0] + Math.sqrt(1 - aPrev) * ex, Math.sqrt(aPrev) * x0[1] + Math.sqrt(1 - aPrev) * ey];
      }
      // DDPM posterior q(x_{t−1} | x_t, x̂₀)
      const b = BETAS[t];
      const c0 = (Math.sqrt(aPrev) * b) / (1 - a);
      const ct = (Math.sqrt(1 - b) * (1 - aPrev)) / (1 - a);
      const sd = Math.sqrt(((1 - aPrev) / (1 - a)) * b);
      return [c0 * x0[0] + ct * x[0] + sd * rng.normal(), c0 * x0[1] + ct * x[1] + sd * rng.normal()];
    });
    return { ...s, t: t - 1, samples, trails: s.trails.map((tr, i) => [...tr, samples[i]]), rngState: rng.state };
  },
  isDone: (s) => s.t < 0,
};

export const nearestDistance = (data: XY[], p: XY) => Math.min(...data.map(([x, y]) => Math.hypot(x - p[0], y - p[1])));
