/** Attention building blocks shared by the attention and Transformer pages. Matrices are row-major number[][]. */
import { createRng } from "@/lib/engine/random";

export type Mat = number[][];

export const matmul = (A: Mat, B: Mat): Mat => A.map((row) => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((row) => row[j]));
export const add = (A: Mat, B: Mat): Mat => A.map((row, i) => row.map((v, j) => v + B[i][j]));

export function softmaxRow(row: number[]): number[] {
  const finite = row.filter(Number.isFinite);
  const m = finite.length ? Math.max(...finite) : 0;
  const e = row.map((v) => (Number.isFinite(v) ? Math.exp(v - m) : 0));
  const z = e.reduce((a, b) => a + b, 0) || 1;
  return e.map((v) => v / z);
}

/** softmax(Q Kᵀ / (√d · temperature) + mask) V. Returns the weights and the output. */
export function attention(Q: Mat, K: Mat, V: Mat, { causal = false, scale = true, temperature = 1 } = {}) {
  const d = Q[0].length;
  const scores = matmul(Q, transpose(K)).map((row, i) =>
    row.map((v, j) => (causal && j > i ? -Infinity : v / ((scale ? Math.sqrt(d) : 1) * temperature))),
  );
  const weights = scores.map(softmaxRow);
  return { scores, weights, out: matmul(weights, V) };
}

/** Sinusoidal positional encoding (Vaswani et al. 2017). */
export function positionalEncoding(n: number, d: number): Mat {
  return Array.from({ length: n }, (_, pos) =>
    Array.from({ length: d }, (_, i) => {
      const angle = pos / 10000 ** ((2 * Math.floor(i / 2)) / d);
      return i % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
    }),
  );
}

export const layerNorm = (X: Mat): Mat =>
  X.map((row) => {
    const mu = row.reduce((a, b) => a + b, 0) / row.length;
    const sd = Math.sqrt(row.reduce((a, b) => a + (b - mu) ** 2, 0) / row.length + 1e-5);
    return row.map((v) => (v - mu) / sd);
  });

export const randomMatrix = (rows: number, cols: number, seed: number, scale = 1): Mat => {
  const rng = createRng(seed);
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => rng.normal() * scale));
};
