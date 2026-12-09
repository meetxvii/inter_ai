import { createRng } from "@/lib/engine/random";

/**
 * LoRA replaces a full weight update dW (d x d) with a product B A of rank r: 2dr numbers instead of d^2.
 * For a fixed target update, the best rank-r approximation is the truncated SVD (Eckart-Young), so the
 * error at each rank is exact. Singular directions come from Jacobi eigen-decomposition of dW^T dW.
 */

export type Matrix = number[][];

export function matmul(a: Matrix, b: Matrix): Matrix {
  return a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
}

export const transpose = (a: Matrix): Matrix => a[0].map((_, j) => a.map((r) => r[j]));
export const frob = (a: Matrix): number => Math.sqrt(a.flat().reduce((s, v) => s + v * v, 0));

/** Eigen-decomposition of a symmetric matrix by cyclic Jacobi. Returns eigenvalues (descending) and eigenvectors as columns. */
export function jacobiEigen(sym: Matrix): { values: number[]; vectors: Matrix } {
  const n = sym.length;
  const a = sym.map((r) => [...r]);
  const v: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i][j] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k];
          const aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p];
          const vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = a.map((_, i) => i).sort((i, j) => a[j][j] - a[i][i]);
  return { values: order.map((i) => a[i][i]), vectors: v.map((row) => order.map((i) => row[i])) };
}

export interface Lora {
  d: number;
  /** The full update a fine-tune would learn. */
  delta: Matrix;
  /** Singular values of delta, descending. */
  sigma: number[];
  vectors: Matrix;
}

/** A target update with `trueRank` strong directions plus small full-rank noise, like real fine-tuning updates. */
export function makeDelta(d: number, trueRank: number, noise: number, seed: number): Lora {
  const rng = createRng(seed);
  const rand = () => Array.from({ length: d }, () => rng.normal());
  let delta: Matrix = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let r = 0; r < trueRank; r++) {
    const u = rand();
    const w = rand();
    const scale = 3 / (r + 1);
    delta = delta.map((row, i) => row.map((x, j) => x + (scale * u[i] * w[j]) / d ** 0.5));
  }
  delta = delta.map((row) => row.map((x) => x + (noise * rng.normal()) / d ** 0.5));
  const { values, vectors } = jacobiEigen(matmul(transpose(delta), delta));
  return { d, delta, sigma: values.map((v) => Math.sqrt(Math.max(v, 0))), vectors };
}

/** Best rank-r approximation: dW V_r V_r^T (V_r = top-r right singular vectors). */
export function approximate(l: Lora, r: number): Matrix {
  if (r <= 0) return l.delta.map((row) => row.map(() => 0));
  const vr = l.vectors.map((row) => row.slice(0, r));
  return matmul(matmul(l.delta, vr), transpose(vr));
}

export function relativeError(l: Lora, r: number): number {
  const approx = approximate(l, r);
  return frob(l.delta.map((row, i) => row.map((x, j) => x - approx[i][j]))) / frob(l.delta);
}

export const loraParams = (d: number, r: number): number => 2 * d * r;
