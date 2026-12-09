import type { StepAlgorithm } from "@/lib/engine/types";
import { initBpe, isBpeDone, stepBpe, type BpeState } from "@/lib/llm/bpe";

export const CORPORA = {
  english: { label: "English words", text: "the cat sat on the mat the cat ate the rat low lower lowest new newer newest the newest cat sat on the lowest mat" },
  code: { label: "Code", text: "def add ( a , b ) : return a + b def sub ( a , b ) : return a - b print ( add ( 1 , 2 ) ) print ( sub ( 3 , 1 ) )" },
  numbers: { label: "Numbers", text: "2024 2025 2026 1999 2000 2001 2024 2026 12345 12346 12347 2025 2024 3000 3001" },
  repeated: { label: "Repeated text", text: "banana bandana banana cabana banana bandana banana cabana" },
} as const;

export type CorpusId = keyof typeof CORPORA;

export interface Params {
  corpus: CorpusId;
  /** Stop after this many merges (the target vocabulary growth). */
  maxMerges: number;
}

export const DEFAULTS: Params = { corpus: "english", maxMerges: 12 };

/** BPE training as a StepAlgorithm: one step = one merge. Params are bound so isDone can see the cap. */
export function tokenizerFor(p: Params): StepAlgorithm<unknown, BpeState> {
  return {
    init: () => initBpe(CORPORA[p.corpus].text),
    step: (s) => (s.merges.length >= p.maxMerges ? s : stepBpe(s)),
    isDone: (s) => s.merges.length >= p.maxMerges || isBpeDone(s),
  };
}
