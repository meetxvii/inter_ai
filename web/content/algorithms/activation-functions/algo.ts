/** Activation functions, their derivatives, and a deep-stack gradient experiment. */
import { createRng } from "@/lib/engine/random";

export const ACTS = {
  sigmoid: "Sigmoid",
  tanh: "Tanh",
  relu: "ReLU",
  leaky: "Leaky ReLU (0.1)",
  elu: "ELU",
  gelu: "GELU",
  silu: "SiLU / Swish",
} as const;
export type ActName = keyof typeof ACTS;

const sig = (z: number) => 1 / (1 + Math.exp(-z));
// Φ via tanh approximation (as in BERT/GPT-2)
const k = Math.sqrt(2 / Math.PI);
const gelu = (z: number) => 0.5 * z * (1 + Math.tanh(k * (z + 0.044715 * z ** 3)));

export function f(a: ActName, z: number): number {
  switch (a) {
    case "sigmoid": return sig(z);
    case "tanh": return Math.tanh(z);
    case "relu": return Math.max(0, z);
    case "leaky": return z > 0 ? z : 0.1 * z;
    case "elu": return z > 0 ? z : Math.exp(z) - 1;
    case "gelu": return gelu(z);
    case "silu": return z * sig(z);
  }
}

export function df(a: ActName, z: number): number {
  switch (a) {
    case "sigmoid": return sig(z) * (1 - sig(z));
    case "tanh": return 1 - Math.tanh(z) ** 2;
    case "relu": return z > 0 ? 1 : 0;
    case "leaky": return z > 0 ? 1 : 0.1;
    case "elu": return z > 0 ? 1 : Math.exp(z);
    case "gelu": {
      const u = k * (z + 0.044715 * z ** 3);
      const t = Math.tanh(u);
      return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * k * (1 + 3 * 0.044715 * z * z);
    }
    case "silu": return sig(z) * (1 + z * (1 - sig(z)));
  }
}

export const recommendedGain = (a: ActName) => (a === "relu" || a === "leaky" || a === "elu" || a === "gelu" || a === "silu" ? 2 : 1);

/**
 * Gradient norm reaching each layer of a random `depth`-layer, `width`-wide net
 * (dL/dh_top = all ones), averaged over a few random inputs. Index 0 = first layer.
 */
export function gradientByLayer(a: ActName, depth: number, init: "recommended" | "xavier", width = 32, seed = 1): number[] {
  const gain = init === "recommended" ? recommendedGain(a) : 1;
  const trials = 4;
  const sums = new Array(depth).fill(0);
  for (let t = 0; t < trials; t++) {
    const rng = createRng(seed * 101 + t);
    const Ws = Array.from({ length: depth }, () => Array.from({ length: width * width }, () => rng.normal() * Math.sqrt(gain / width)));
    let h = Array.from({ length: width }, () => rng.normal());
    const zs: number[][] = [];
    for (const W of Ws) {
      const z = new Array(width).fill(0);
      for (let i = 0; i < width; i++) for (let j = 0; j < width; j++) z[i] += W[i * width + j] * h[j];
      zs.push(z);
      h = z.map((v) => f(a, v));
    }
    let g = new Array(width).fill(1);
    for (let l = depth - 1; l >= 0; l--) {
      const d = g.map((v, i) => v * df(a, zs[l][i]));
      const next = new Array(width).fill(0);
      for (let i = 0; i < width; i++) for (let j = 0; j < width; j++) next[j] += Ws[l][i * width + j] * d[i];
      g = next;
      sums[l] += Math.hypot(...g);
    }
  }
  return sums.map((v) => v / trials);
}
