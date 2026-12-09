import { compression, encode, END, initBpe, isBpeDone, stepBpe, type BpeState } from "@/lib/llm/bpe";

/** Training text for the vocabulary-size lab: a small, repetitive paragraph (real tokenizers train on terabytes). */
export const TRAIN_TEXT =
  "the quick brown fox jumps over the lazy dog the dog barks and the fox runs away the fox is quick and the dog is lazy " +
  "a quick fox and a lazy dog play in the green garden the garden is quiet and the dogs and foxes are happy " +
  "the brown dog runs in the garden and the quick fox jumps over the garden wall";

/** Text the tokenizer never saw: shared words, new words, and a number. */
export const HELD_OUT = "the quickest foxes jumped over lazier dogs in a quiet garden 2026";

export const BUDGETS = [0, 4, 8, 16, 32, 64] as const;

export interface BudgetScore {
  merges: number;
  vocab: number;
  trainTokens: number;
  heldTokens: number;
  heldCharsPerToken: number;
  /** Share of held-out tokens that are single characters (the tokenizer had no better piece). */
  heldSingleChar: number;
}

export function trainTo(text: string, n: number): BpeState {
  let s = initBpe(text);
  for (let i = 0; i < n && !isBpeDone(s); i++) s = stepBpe(s);
  return s;
}

export function scoreBudget(n: number): BudgetScore {
  const s = trainTo(TRAIN_TEXT, n);
  const train = encode(TRAIN_TEXT, s.merges);
  const held = encode(HELD_OUT, s.merges);
  return {
    merges: s.merges.length,
    vocab: s.vocab.length,
    trainTokens: train.length,
    heldTokens: held.length,
    heldCharsPerToken: compression(HELD_OUT, held),
    heldSingleChar: held.filter((t) => t.replace(END, "").length <= 1).length / held.length,
  };
}
