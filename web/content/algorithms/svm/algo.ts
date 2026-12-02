/**
 * Soft-margin kernel SVM trained with SMO (Platt 1998): error cache + second-choice heuristic.
 * One step = one pass over all dual variables α. Labels are mapped to ±1.
 */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import type { StepAlgorithm } from "@/lib/engine/types";

export type Kernel = "linear" | "rbf";

export interface Params {
  dataset: Dataset2D;
  noise: number;
  seed: number;
  kernel: Kernel;
  C: number;
  gamma: number;
}

export interface State {
  params: Params;
  train: LabeledPoint[];
  test: LabeledPoint[];
  /** ±1 labels */
  y: number[];
  /** Precomputed kernel matrix, shared (never mutated) across states. */
  K: Float64Array;
  alpha: number[];
  b: number;
  passes: number;
  quietPasses: number;
  lastChanged: number;
  rngState: number;
}

export const DEFAULTS: Params = { dataset: "blobs", noise: 0.12, seed: 23, kernel: "linear", C: 1, gamma: 2 };
export const TOL = 1e-3;
export const QUIET_PASSES = 2;
export const MAX_PASSES = 300;

export function kernel(k: Kernel, gamma: number, ax: number, ay: number, bx: number, by: number): number {
  return k === "linear" ? ax * bx + ay * by : Math.exp(-gamma * ((ax - bx) ** 2 + (ay - by) ** 2));
}

/** Decision value f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b, summing only support vectors. */
export function decision(s: Pick<State, "alpha" | "y" | "train" | "b" | "params">, x: number, y: number): number {
  let f = s.b;
  for (let i = 0; i < s.alpha.length; i++) {
    if (s.alpha[i] > 1e-8) f += s.alpha[i] * s.y[i] * kernel(s.params.kernel, s.params.gamma, s.train[i].x, s.train[i].y, x, y);
  }
  return f;
}

/** w for the linear kernel (for margin width). */
export function linearW(s: Pick<State, "alpha" | "y" | "train">): [number, number] {
  let wx = 0;
  let wy = 0;
  s.alpha.forEach((a, i) => {
    wx += a * s.y[i] * s.train[i].x;
    wy += a * s.y[i] * s.train[i].y;
  });
  return [wx, wy];
}

export const supportVectors = (s: Pick<State, "alpha">) => s.alpha.flatMap((a, i) => (a > 1e-6 ? [i] : []));

export function accuracy(s: State, data: LabeledPoint[]): number {
  return data.filter((p) => (decision(s, p.x, p.y) >= 0 ? 1 : 0) === p.label).length / data.length;
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeClassification2D(params.dataset, { n: 160, noise: params.noise, seed: params.seed });
    const test = makeClassification2D(params.dataset, { n: 200, noise: params.noise, seed: params.seed + 1000 });
    const n = train.length;
    const K = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const v = kernel(params.kernel, params.gamma, train[i].x, train[i].y, train[j].x, train[j].y);
        K[i * n + j] = v;
        K[j * n + i] = v;
      }
    }
    return {
      params, train, test, y: train.map((p) => (p.label === 1 ? 1 : -1)), K,
      alpha: new Array(n).fill(0), b: 0, passes: 0, quietPasses: 0, lastChanged: 0, rngState: createRng(params.seed).state,
    };
  },

  step(s) {
    const { C } = s.params;
    const n = s.alpha.length;
    const { K, y } = s;
    const alpha = s.alpha.slice();
    let b = s.b;
    const rng = createRng(s.rngState);

    // Error cache E_k = f(x_k) − y_k, kept up to date after every successful pair update.
    const E = new Array<number>(n);
    for (let k = 0; k < n; k++) {
      let v = b;
      for (let m = 0; m < n; m++) if (alpha[m] !== 0) v += alpha[m] * y[m] * K[m * n + k];
      E[k] = v - y[k];
    }

    const takeStep = (i: number, j: number): boolean => {
      if (i === j) return false;
      const ai = alpha[i];
      const aj = alpha[j];
      const L = y[i] !== y[j] ? Math.max(0, aj - ai) : Math.max(0, ai + aj - C);
      const H = y[i] !== y[j] ? Math.min(C, C + aj - ai) : Math.min(C, ai + aj);
      if (H - L < 1e-12) return false;
      const eta = 2 * K[i * n + j] - K[i * n + i] - K[j * n + j];
      if (eta >= 0) return false;
      const ajNew = Math.min(H, Math.max(L, aj - (y[j] * (E[i] - E[j])) / eta));
      if (Math.abs(ajNew - aj) < 1e-7) return false;
      const aiNew = ai + y[i] * y[j] * (aj - ajNew);
      const b1 = b - E[i] - y[i] * (aiNew - ai) * K[i * n + i] - y[j] * (ajNew - aj) * K[i * n + j];
      const b2 = b - E[j] - y[i] * (aiNew - ai) * K[i * n + j] - y[j] * (ajNew - aj) * K[j * n + j];
      const bNew = aiNew > 0 && aiNew < C ? b1 : ajNew > 0 && ajNew < C ? b2 : (b1 + b2) / 2;
      const di = y[i] * (aiNew - ai);
      const dj = y[j] * (ajNew - aj);
      for (let k = 0; k < n; k++) E[k] += di * K[i * n + k] + dj * K[j * n + k] + (bNew - b);
      alpha[i] = aiNew;
      alpha[j] = ajNew;
      b = bNew;
      return true;
    };

    let changed = 0;
    for (let i = 0; i < n; i++) {
      const r = y[i] * E[i];
      if (!((r < -TOL && alpha[i] < C) || (r > TOL && alpha[i] > 0))) continue;
      // Second-choice heuristic: the partner with the largest |E_i − E_j| first, then everyone else.
      let best = -1;
      let gap = -1;
      for (let k = 0; k < n; k++) {
        const g = Math.abs(E[i] - E[k]);
        if (k !== i && g > gap) {
          gap = g;
          best = k;
        }
      }
      if (takeStep(i, best)) {
        changed++;
        continue;
      }
      const offset = rng.int(n);
      for (let t = 0; t < n; t++) {
        if (takeStep(i, (offset + t) % n)) {
          changed++;
          break;
        }
      }
    }
    return {
      ...s, alpha, b, passes: s.passes + 1, lastChanged: changed,
      quietPasses: changed === 0 ? s.quietPasses + 1 : 0, rngState: rng.state,
    };
  },

  isDone: (s) => s.quietPasses >= QUIET_PASSES || s.passes >= MAX_PASSES,
};
