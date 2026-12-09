/**
 * Byte-pair encoding on characters, step by step. Training repeatedly merges the most
 * frequent adjacent pair into a new token. Pure and deterministic: ties break by the
 * pair's text so runs are reproducible. (Real tokenizers work on bytes and pre-split
 * on whitespace; this keeps the same merge loop on a readable alphabet.)
 */

export const END = "▁"; // word-boundary marker, like SentencePiece

export interface Merge {
  pair: [string, string];
  token: string;
  count: number;
}

export interface BpeState {
  /** Word → how many times it occurs. */
  words: { symbols: string[]; count: number }[];
  merges: Merge[];
  vocab: string[];
}

export function initBpe(corpus: string): BpeState {
  const counts = new Map<string, number>();
  for (const w of corpus.toLowerCase().split(/\s+/).filter(Boolean)) counts.set(w, (counts.get(w) ?? 0) + 1);
  const words = [...counts.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([w, count]) => ({ symbols: [...w, END], count }));
  const vocab = [...new Set(words.flatMap((w) => w.symbols))].sort();
  return { words, merges: [], vocab };
}

export function pairCounts(state: BpeState): Map<string, { pair: [string, string]; count: number }> {
  const out = new Map<string, { pair: [string, string]; count: number }>();
  for (const { symbols, count } of state.words) {
    for (let i = 0; i < symbols.length - 1; i++) {
      const key = `${symbols[i]}\u0000${symbols[i + 1]}`;
      const e = out.get(key);
      if (e) e.count += count;
      else out.set(key, { pair: [symbols[i], symbols[i + 1]], count });
    }
  }
  return out;
}

/** Best pair: highest count, ties by pair text. Undefined when nothing is left to merge. */
export function bestPair(state: BpeState): { pair: [string, string]; count: number } | undefined {
  let best: { pair: [string, string]; count: number } | undefined;
  for (const e of pairCounts(state).values()) {
    if (!best || e.count > best.count || (e.count === best.count && e.pair.join("") < best.pair.join(""))) best = e;
  }
  return best && best.count >= 2 ? best : undefined;
}

function applyMerge(symbols: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < symbols.length; i++) {
    if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(symbols[i]);
  }
  return out;
}

/** One merge. PURE: returns a new state; returns the same-shaped state unchanged when done. */
export function stepBpe(state: BpeState): BpeState {
  const best = bestPair(state);
  if (!best) return state;
  const token = best.pair[0] + best.pair[1];
  return {
    words: state.words.map((w) => ({ ...w, symbols: applyMerge(w.symbols, best.pair[0], best.pair[1]) })),
    merges: [...state.merges, { pair: best.pair, token, count: best.count }],
    vocab: [...state.vocab, token],
  };
}

export function isBpeDone(state: BpeState): boolean {
  return !bestPair(state);
}

/** Tokenise new text with the learned merges, applied in training order. */
export function encode(text: string, merges: Merge[]): string[] {
  const out: string[] = [];
  for (const w of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    let symbols = [...w, END];
    for (const m of merges) symbols = applyMerge(symbols, m.pair[0], m.pair[1]);
    out.push(...symbols);
  }
  return out;
}

/** Characters per token (each word counts its boundary marker too, so zero merges gives exactly 1). */
export function compression(text: string, tokens: string[]): number {
  const chars = text.toLowerCase().split(/\s+/).filter(Boolean).reduce((n, w) => n + [...w].length + 1, 0);
  return tokens.length ? chars / tokens.length : 0;
}
