/**
 * Forward (and backward) a mini-batch through a deep random fully-connected
 * net and report per-layer statistics. Used by the weight-init and batch-norm pages.
 */
import { createRng } from "@/lib/engine/random";

export type DeepAct = "tanh" | "relu" | "linear";
export type Init = "zeros" | "small" | "large" | "xavier" | "he";

export const INITS: Record<Init, string> = {
  zeros: "All zeros",
  small: "Too small (σ = 0.01)",
  large: "Too large (σ = 1)",
  xavier: "Xavier / Glorot (σ² = 1/n)",
  he: "He / Kaiming (σ² = 2/n)",
};

export interface DeepOptions {
  depth: number;
  width: number;
  batch: number;
  act: DeepAct;
  init: Init;
  /** Batch-normalise every pre-activation (γ = 1, β = 0). */
  batchNorm: boolean;
  /** Multiplies the init std (to stress-test BN). */
  scale?: number;
  seed?: number;
}

export interface LayerStats {
  /** Std of the activations (post-nonlinearity) over batch × units. */
  std: number;
  mean: number;
  /** Fraction of exactly-zero activations (dead ReLUs). */
  zeroFrac: number;
  /** Norm of dL/dh at this layer (L = sum of top activations). */
  gradNorm: number;
  /** A sample of activations for histograms. */
  sample: number[];
  /** Units whose activations are identical across the batch to the first unit (symmetry). */
  identicalUnits: number;
}

const act = (a: DeepAct, z: number) => (a === "tanh" ? Math.tanh(z) : a === "relu" ? Math.max(0, z) : z);
const dact = (a: DeepAct, z: number) => (a === "tanh" ? 1 - Math.tanh(z) ** 2 : a === "relu" ? (z > 0 ? 1 : 0) : 1);

export function initStd(init: Init, n: number): number {
  switch (init) {
    case "zeros": return 0;
    case "small": return 0.01;
    case "large": return 1;
    case "xavier": return Math.sqrt(1 / n);
    case "he": return Math.sqrt(2 / n);
  }
}

export function deepStats(o: DeepOptions): LayerStats[] {
  const rng = createRng(o.seed ?? 7);
  const { width: n, batch: B } = o;
  const std = initStd(o.init, n) * (o.scale ?? 1);
  const Ws = Array.from({ length: o.depth }, () => Array.from({ length: n * n }, () => rng.normal() * std));
  // H[b][i]: batch of inputs ~ N(0, 1)
  let H = Array.from({ length: B }, () => Array.from({ length: n }, () => rng.normal()));
  const Zs: number[][][] = [];
  const Hs: number[][][] = [];
  const BNs: { mu: number[]; sd: number[] }[] = [];
  for (const W of Ws) {
    let Z = H.map((h) => {
      const z = new Array(n).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) z[i] += W[i * n + j] * h[j];
      return z;
    });
    if (o.batchNorm) {
      const mu = new Array(n).fill(0);
      const sd = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        for (let b = 0; b < B; b++) mu[i] += Z[b][i] / B;
        for (let b = 0; b < B; b++) sd[i] += (Z[b][i] - mu[i]) ** 2 / B;
        sd[i] = Math.sqrt(sd[i] + 1e-5);
      }
      BNs.push({ mu, sd });
      Z = Z.map((z) => z.map((v, i) => (v - mu[i]) / sd[i]));
    }
    Zs.push(Z);
    H = Z.map((z) => z.map((v) => act(o.act, v)));
    Hs.push(H);
  }
  // Backward from L = Σ top activations (batch-norm treated as a fixed rescaling, for intuition).
  const grads = new Array(o.depth).fill(0);
  let G = H.map((h) => h.map(() => 1));
  for (let l = o.depth - 1; l >= 0; l--) {
    grads[l] = Math.sqrt(G.reduce((s, g) => s + g.reduce((t, v) => t + v * v, 0), 0) / B);
    const D = G.map((g, b) => g.map((v, i) => v * dact(o.act, Zs[l][b][i]) / (o.batchNorm ? BNs[l].sd[i] : 1)));
    G = D.map((d) => {
      const out = new Array(n).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[j] += Ws[l][i * n + j] * d[i];
      return out;
    });
  }
  return Hs.map((Hl, l) => {
    const flat = Hl.flat();
    const mean = flat.reduce((s, v) => s + v, 0) / flat.length;
    const sd = Math.sqrt(flat.reduce((s, v) => s + (v - mean) ** 2, 0) / flat.length);
    let identical = 0;
    for (let i = 1; i < n; i++) if (Hl.every((h) => Math.abs(h[i] - h[0]) < 1e-12)) identical++;
    return { std: sd, mean, zeroFrac: flat.filter((v) => v === 0).length / flat.length, gradNorm: grads[l], sample: flat.slice(0, 2000), identicalUnits: identical };
  });
}
