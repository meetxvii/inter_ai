import { decodeFor, lm, shapedProbs, softmax, type DecodeParams, type DecodeState } from "@/lib/llm/sampling";

export { decodeFor, lm, shapedProbs, softmax };
export type { DecodeParams, DecodeState };

export const DEFAULTS: DecodeParams = { seed: 3, start: "the", temperature: 1, topK: 0, topP: 1, greedy: false, maxTokens: 24 };
