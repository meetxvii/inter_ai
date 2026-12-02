/** Skip-gram word2vec with negative sampling, 2-D vectors. One step = one epoch over the corpus. */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export const TOPICS = {
  animals: { nouns: ["cat", "dog", "horse", "cow"], verbs: ["eats", "runs", "sleeps"] },
  colours: { nouns: ["red", "blue", "green", "yellow"], verbs: ["paint", "bright", "shade"] },
  numbers: { nouns: ["one", "two", "three", "four"], verbs: ["count", "plus", "times"] },
} as const;
export type Topic = keyof typeof TOPICS;

export const VOCAB: { word: string; topic: Topic }[] = (Object.keys(TOPICS) as Topic[]).flatMap((t) => [...TOPICS[t].nouns, ...TOPICS[t].verbs].map((word) => ({ word, topic: t })));
const INDEX = new Map(VOCAB.map((v, i) => [v.word, i]));

export function makeCorpus(seed: number, sentences = 240): number[][] {
  const rng = createRng(seed);
  const topics = Object.keys(TOPICS) as Topic[];
  return Array.from({ length: sentences }, () => {
    const t = TOPICS[topics[rng.int(3)]];
    return [t.nouns[rng.int(t.nouns.length)], t.verbs[rng.int(t.verbs.length)], t.nouns[rng.int(t.nouns.length)], t.verbs[rng.int(t.verbs.length)]].map((w) => INDEX.get(w)!);
  });
}

export interface Params {
  window: number;
  negatives: number;
  lr: number;
  seed: number;
}

export interface State {
  params: Params;
  corpus: number[][];
  W: number[][];
  C: number[][];
  epoch: number;
  loss: number;
  rngState: number;
  trail: Trail<{ epoch: number; loss: number }> | null;
}

export const MAX_EPOCHS = 80;
export const DEFAULTS: Params = { window: 2, negatives: 3, lr: 0.05, seed: 1 };
const sig = (z: number) => 1 / (1 + Math.exp(-z));
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1];

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const rng = createRng(params.seed);
    const vec = () => [rng.normal() * 0.3, rng.normal() * 0.3];
    return { params, corpus: makeCorpus(params.seed + 9), W: VOCAB.map(vec), C: VOCAB.map(vec), epoch: 0, loss: NaN, rngState: rng.state, trail: null };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const W = s.W.map((v) => v.slice());
    const C = s.C.map((v) => v.slice());
    const { window, negatives, lr } = s.params;
    let loss = 0;
    let pairs = 0;
    for (const sent of s.corpus) {
      for (let i = 0; i < sent.length; i++) {
        for (let j = Math.max(0, i - window); j <= Math.min(sent.length - 1, i + window); j++) {
          if (j === i) continue;
          const w = sent[i];
          const targets = [sent[j], ...Array.from({ length: negatives }, () => rng.int(VOCAB.length))];
          const gw = [0, 0];
          targets.forEach((c, k) => {
            const label = k === 0 ? 1 : 0;
            const p = sig(dot(W[w], C[c]));
            loss -= Math.log(label ? Math.max(p, 1e-9) : Math.max(1 - p, 1e-9));
            const g = p - label;
            gw[0] += g * C[c][0];
            gw[1] += g * C[c][1];
            C[c][0] -= lr * g * W[w][0];
            C[c][1] -= lr * g * W[w][1];
          });
          W[w][0] -= lr * gw[0];
          W[w][1] -= lr * gw[1];
          pairs++;
        }
      }
    }
    const epoch = s.epoch + 1;
    return { ...s, W, C, epoch, loss: loss / pairs, rngState: rng.state, trail: pushTrail(s.trail, { epoch, loss: loss / pairs }) };
  },
  isDone: (s) => s.epoch >= MAX_EPOCHS,
};

export const cosine = (a: number[], b: number[]) => dot(a, b) / (Math.hypot(...a) * Math.hypot(...b) || 1);

export function topicSimilarity(W: number[][]) {
  let within = 0, nw = 0, across = 0, na = 0;
  for (let i = 0; i < VOCAB.length; i++)
    for (let j = i + 1; j < VOCAB.length; j++) {
      const c = cosine(W[i], W[j]);
      if (VOCAB[i].topic === VOCAB[j].topic) { within += c; nw++; } else { across += c; na++; }
    }
  return { within: within / nw, across: across / na };
}
