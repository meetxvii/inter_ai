/** One Transformer block forward pass (pre-norm) with fixed random weights, for visualisation. */
import { add, attention, layerNorm, matmul, positionalEncoding, randomMatrix, type Mat } from "@/lib/ml/attention";
import { createRng } from "@/lib/engine/random";

export const D = 16;

export const SENTENCES = {
  cat: "the cat sat on the mat",
  bank: "she sat by the river bank",
  code: "if x is none return zero",
} as const;

/** Deterministic pseudo-embedding per word (same word → same vector). */
export function embed(word: string): number[] {
  let h = 2166136261;
  for (const ch of word) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  const rng = createRng(h >>> 0);
  return Array.from({ length: D }, () => rng.normal());
}

export interface BlockOptions {
  heads: number;
  positional: boolean;
  causal: boolean;
}

export function forwardBlock(words: string[], o: BlockOptions) {
  const X0: Mat = words.map(embed);
  const pe = positionalEncoding(words.length, D);
  const X = o.positional ? add(X0, pe) : X0;
  const H = layerNorm(X);
  const dh = D / o.heads;
  const heads = Array.from({ length: o.heads }, (_, k) => {
    const Wq = randomMatrix(D, dh, 100 + k, 1 / Math.sqrt(D));
    const Wk = randomMatrix(D, dh, 200 + k, 1 / Math.sqrt(D));
    const Wv = randomMatrix(D, dh, 300 + k, 1 / Math.sqrt(D));
    return attention(matmul(H, Wq), matmul(H, Wk), matmul(H, Wv), { causal: o.causal });
  });
  const concat = heads[0].out.map((_, i) => heads.flatMap((h) => h.out[i]));
  const attnOut = matmul(concat, randomMatrix(D, D, 400, 1 / Math.sqrt(D)));
  const afterAttn = add(X, attnOut);
  const ff = matmul(matmul(layerNorm(afterAttn), randomMatrix(D, 4 * D, 500, 1 / Math.sqrt(D))).map((r) => r.map((v) => Math.max(0, v))), randomMatrix(4 * D, D, 600, 1 / Math.sqrt(4 * D)));
  const out = add(afterAttn, ff);
  return { X, pe, heads: heads.map((h) => h.weights), afterAttn, out };
}
