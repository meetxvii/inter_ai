import type { StepAlgorithm } from "@/lib/engine/types";
import { createRng } from "@/lib/engine/random";

/** Softmax with temperature. T→0 approaches argmax; T=1 is the model's own distribution; T>1 flattens. */
export function softmax(logits: number[], temperature = 1): number[] {
  const t = Math.max(temperature, 1e-6);
  const scaled = logits.map((l) => l / t);
  const m = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - m));
  const z = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / z);
}

/** Keep the k most probable tokens (ties keep lower index first), renormalise. Others become 0. */
export function topK(probs: number[], k: number): number[] {
  const keep = new Set(
    probs
      .map((p, i) => [p, i] as const)
      .sort((a, b) => b[0] - a[0] || a[1] - b[1])
      .slice(0, Math.max(1, k))
      .map(([, i]) => i),
  );
  return renormalise(probs.map((p, i) => (keep.has(i) ? p : 0)));
}

/** Nucleus sampling: keep the smallest set of top tokens whose cumulative probability reaches p. */
export function topP(probs: number[], p: number): number[] {
  const order = probs.map((q, i) => [q, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const keep = new Set<number>();
  let cum = 0;
  for (const [q, i] of order) {
    keep.add(i);
    cum += q;
    if (cum >= p - 1e-12) break;
  }
  return renormalise(probs.map((q, i) => (keep.has(i) ? q : 0)));
}

function renormalise(v: number[]): number[] {
  const z = v.reduce((a, b) => a + b, 0);
  return z > 0 ? v.map((x) => x / z) : v;
}

export function entropy(probs: number[]): number {
  return -probs.reduce((h, p) => (p > 0 ? h + p * Math.log2(p) : h), 0);
}

export function argmax(probs: number[]): number {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return best;
}

/** Inverse-CDF sample from a distribution using u in [0, 1). */
export function sampleFrom(probs: number[], u: number): number {
  let cum = 0;
  for (let i = 0; i < probs.length; i++) {
    cum += probs[i];
    if (u < cum) return i;
  }
  return probs.findLastIndex((p) => p > 0);
}

/* ---------------------------------------------------------------- toy bigram LM */

export const TOY_CORPUS =
  "the cat sat on the mat . the cat ate the fish . the dog sat on the rug . the dog ate the bone . a cat saw a dog . a dog saw a cat . the fish sat on the mat .";

export interface ToyLm {
  vocab: string[];
  /** logits[i][j] = log P(next = j | previous = i), with add-0.1 smoothing. */
  logits: number[][];
}

export function buildToyLm(corpus: string = TOY_CORPUS): ToyLm {
  const toks = corpus.split(/\s+/).filter(Boolean);
  const vocab = [...new Set(toks)].sort();
  const idx = new Map(vocab.map((w, i) => [w, i]));
  const counts = vocab.map(() => vocab.map(() => 0.1));
  for (let i = 0; i < toks.length - 1; i++) counts[idx.get(toks[i])!][idx.get(toks[i + 1])!] += 1;
  const logits = counts.map((row) => {
    const z = row.reduce((a, b) => a + b, 0);
    return row.map((c) => Math.log(c / z));
  });
  return { vocab, logits };
}

/* ---------------------------------------------------------------- generation as a StepAlgorithm */

export interface DecodeParams {
  seed: number;
  start: string;
  temperature: number;
  /** 0 = off. */
  topK: number;
  /** 1 = off. */
  topP: number;
  /** true = always take the most probable token (ignores the sampler). */
  greedy: boolean;
  maxTokens: number;
}

export interface DecodeState {
  tokens: number[];
  /** Distribution actually sampled from at the last step (after temperature, top-k, top-p). */
  lastProbs: number[];
  /** The model's raw (T=1) distribution at the last step. */
  lastRaw: number[];
  /** Sum of log2 P_raw(chosen token): how surprising the text is to the model. */
  logProb: number;
  rngState: number;
}

export const lm = buildToyLm();

export function shapedProbs(p: Pick<DecodeParams, "temperature" | "topK" | "topP">, logits: number[]): number[] {
  let probs = softmax(logits, p.temperature);
  if (p.topK > 0) probs = topK(probs, p.topK);
  if (p.topP < 1) probs = topP(probs, p.topP);
  return probs;
}

/** Bind params so step() can see them. PURE: the RNG is rebuilt from the stored state each step. */
export function decodeFor(p: DecodeParams): StepAlgorithm<unknown, DecodeState> {
  return {
    init: () => ({ tokens: [Math.max(0, lm.vocab.indexOf(p.start))], lastProbs: [], lastRaw: [], logProb: 0, rngState: createRng(p.seed).state }),
    step(s) {
      if (s.tokens.length > p.maxTokens) return s;
      const prev = s.tokens[s.tokens.length - 1];
      const logits = lm.logits[prev];
      const raw = softmax(logits, 1);
      const probs = shapedProbs(p, logits);
      const rng = createRng(s.rngState);
      const next = p.greedy ? argmax(probs) : sampleFrom(probs, rng.next());
      return {
        tokens: [...s.tokens, next],
        lastProbs: probs,
        lastRaw: raw,
        logProb: s.logProb + Math.log2(raw[next]),
        rngState: rng.state,
      };
    },
    isDone: (s) => s.tokens.length > p.maxTokens,
  };
}
