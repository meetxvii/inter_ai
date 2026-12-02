/**
 * Linear regression by full-batch gradient descent on 1-D data, with optional
 * quadratic feature and MSE or Huber loss. One step = one gradient step.
 * Parameters θ = [b, w, c] for ŷ = b + w·x + c·x².
 */
import { makeRegression1D, type Dataset1D, type Point1D } from "@/lib/datasets/regression1d";
import { pushTrail, shouldRecord, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export type Features = "line" | "quadratic";
export type Loss = "mse" | "huber";

export interface Params {
  dataset: Dataset1D;
  noise: number;
  seed: number;
  features: Features;
  loss: Loss;
  lr: number;
}

export interface TrailPoint {
  step: number;
  loss: number;
  b: number;
  w: number;
}

export interface State {
  params: Params;
  data: Point1D[];
  theta: number[];
  step: number;
  loss: number;
  gradNorm: number;
  /** Closed-form least-squares solution (reference line). */
  closed: number[];
  trail: Trail<TrailPoint>;
}

export const HUBER_DELTA = 0.3;

export const DEFAULTS: Params = { dataset: "linear", noise: 0.15, seed: 3, features: "line", loss: "mse", lr: 0.3 };

const START = [-0.8, -0.6, 0];

export const phi = (x: number, features: Features) => (features === "line" ? [1, x] : [1, x, x * x]);

export function predict(theta: number[], x: number): number {
  return theta[0] + theta[1] * x + (theta.length > 2 ? theta[2] * x * x : 0);
}

/** Mean loss and its gradient. MSE = mean r²; Huber is quadratic within ±δ, linear outside. */
export function lossAndGrad(theta: number[], data: Point1D[], features: Features, loss: Loss) {
  const grad = new Array(theta.length).fill(0);
  let total = 0;
  for (const p of data) {
    const f = phi(p.x, features);
    const r = predict(theta, p.x) - p.y;
    let g: number;
    if (loss === "mse" || Math.abs(r) <= HUBER_DELTA) {
      total += loss === "mse" ? r * r : 0.5 * r * r;
      g = loss === "mse" ? 2 * r : r;
    } else {
      total += HUBER_DELTA * (Math.abs(r) - 0.5 * HUBER_DELTA);
      g = HUBER_DELTA * Math.sign(r);
    }
    for (let k = 0; k < theta.length; k++) grad[k] += g * f[k];
  }
  const n = data.length;
  return { loss: total / n, grad: grad.map((g) => g / n) };
}

/** Normal equation via Gaussian elimination: (ΦᵀΦ) θ = Φᵀ y. */
export function closedForm(data: Point1D[], features: Features): number[] {
  const d = features === "line" ? 2 : 3;
  const A = Array.from({ length: d }, () => new Array(d + 1).fill(0));
  for (const p of data) {
    const f = phi(p.x, features);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) A[i][j] += f[i] * f[j];
      A[i][d] += f[i] * p.y;
    }
  }
  for (let c = 0; c < d; c++) {
    let pivot = c;
    for (let r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[pivot][c])) pivot = r;
    [A[c], A[pivot]] = [A[pivot], A[c]];
    for (let r = 0; r < d; r++) {
      if (r === c) continue;
      const k = A[r][c] / A[c][c];
      for (let j = c; j <= d; j++) A[r][j] -= k * A[c][j];
    }
  }
  return A.map((row, i) => row[d] / A[i][i]);
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const data = makeRegression1D(params.dataset, { n: 40, noise: params.noise, seed: params.seed });
    const theta = START.slice(0, params.features === "line" ? 2 : 3);
    const { loss, grad } = lossAndGrad(theta, data, params.features, params.loss);
    return {
      params,
      data,
      theta,
      step: 0,
      loss,
      gradNorm: Math.hypot(...grad),
      closed: closedForm(data, params.features),
      trail: pushTrail(null, { step: 0, loss, b: theta[0], w: theta[1] }),
    };
  },
  step(s) {
    const { grad } = lossAndGrad(s.theta, s.data, s.params.features, s.params.loss);
    const theta = s.theta.map((t, k) => t - s.params.lr * grad[k]);
    const next = lossAndGrad(theta, s.data, s.params.features, s.params.loss);
    const step = s.step + 1;
    return {
      ...s,
      theta,
      step,
      loss: next.loss,
      gradNorm: Math.hypot(...next.grad),
      trail: shouldRecord(step) ? pushTrail(s.trail, { step, loss: next.loss, b: theta[0], w: theta[1] }) : s.trail,
    };
  },
  isDone: (s) => !Number.isFinite(s.loss) || s.loss > 1e6 || s.gradNorm < 1e-6,
};
