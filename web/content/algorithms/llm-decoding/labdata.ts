import { decodeFor, lm, type DecodeParams } from "@/lib/llm/sampling";

export interface Sampler {
  id: string;
  label: string;
  settings: Pick<DecodeParams, "temperature" | "topK" | "topP" | "greedy">;
}

export const SAMPLERS: Sampler[] = [
  { id: "greedy", label: "Greedy (argmax)", settings: { temperature: 1, topK: 0, topP: 1, greedy: true } },
  { id: "t05", label: "Temperature 0.5", settings: { temperature: 0.5, topK: 0, topP: 1, greedy: false } },
  { id: "t10", label: "Temperature 1.0 (pure sampling)", settings: { temperature: 1, topK: 0, topP: 1, greedy: false } },
  { id: "t20", label: "Temperature 2.0", settings: { temperature: 2, topK: 0, topP: 1, greedy: false } },
  { id: "k3", label: "Top-k = 3", settings: { temperature: 1, topK: 3, topP: 1, greedy: false } },
  { id: "p08", label: "Top-p = 0.8", settings: { temperature: 1, topK: 0, topP: 0.8, greedy: false } },
];

export const SEEDS = 30;
export const LENGTH = 24;

export interface SamplerScore {
  /** 2^(mean negative log2-prob under the model's own T=1 distribution): how surprising the text is to the model. */
  perplexity: number;
  /** Unique bigrams / bigrams: 1 = never repeats a pair. */
  distinct2: number;
  /** Share of 3-grams that already occurred earlier in the same text. */
  repeat3: number;
}

export function generate(settings: Sampler["settings"], seed: number): { tokens: number[]; logProb: number } {
  const a = decodeFor({ ...settings, seed, start: "the", maxTokens: LENGTH });
  let s = a.init({});
  while (!a.isDone!(s)) s = a.step(s);
  return { tokens: s.tokens, logProb: s.logProb };
}

export function scoreSampler(settings: Sampler["settings"]): SamplerScore {
  let nll = 0;
  let steps = 0;
  let uniq = 0;
  let bigrams = 0;
  let rep = 0;
  let tri = 0;
  for (let seed = 1; seed <= SEEDS; seed++) {
    const { tokens, logProb } = generate(settings, seed);
    nll += -logProb;
    steps += tokens.length - 1;
    const bg = new Set<string>();
    for (let i = 0; i < tokens.length - 1; i++) bg.add(`${tokens[i]},${tokens[i + 1]}`);
    uniq += bg.size;
    bigrams += tokens.length - 1;
    const seen = new Set<string>();
    for (let i = 0; i < tokens.length - 2; i++) {
      const k = `${tokens[i]},${tokens[i + 1]},${tokens[i + 2]}`;
      if (seen.has(k)) rep++;
      seen.add(k);
      tri++;
    }
  }
  return { perplexity: 2 ** (nll / steps), distinct2: uniq / bigrams, repeat3: rep / tri };
}

export function sampleText(settings: Sampler["settings"], seed: number): string {
  return generate(settings, seed).tokens.map((t) => lm.vocab[t]).join(" ");
}
