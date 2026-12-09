import type { StepAlgorithm } from "@/lib/engine/types";

/**
 * Cost model for autoregressive generation with and without a KV cache.
 *
 * Generating G tokens takes G forward passes. Pass 0 is the *prefill*: it reads the whole
 * prompt (P tokens). Pass k >= 1 adds one token, so the context is n = P + k tokens.
 *   - Without a cache every pass recomputes keys and values for all n tokens.
 *   - With a cache only the new token is processed; earlier keys/values are read from memory.
 * "Attention pairs" counts (query, key) pairs scored: a causal pass over m new tokens that
 * attend to n total keys scores m(2n - m + 1)/2 pairs.
 */

export interface KvConfig {
  layers: number;
  /** Key/value heads (equal to query heads for plain multi-head attention; fewer for GQA/MQA). */
  kvHeads: number;
  headDim: number;
  /** 2 = fp16/bf16, 1 = int8. */
  bytesPerValue: number;
}

export const MODEL_7B: KvConfig = { layers: 32, kvHeads: 32, headDim: 128, bytesPerValue: 2 };

/** Bytes of K and V stored per token, across all layers. */
export function kvBytesPerToken(c: KvConfig): number {
  return 2 * c.layers * c.kvHeads * c.headDim * c.bytesPerValue;
}

/** (query, key) pairs scored when `m` new tokens attend causally to `n` total tokens (the new ones included). */
export function attentionPairs(m: number, n: number): number {
  return (m * (2 * n - m + 1)) / 2;
}

export interface PassCost {
  /** Tokens whose keys/values/activations are computed in this pass. */
  processed: number;
  pairs: number;
  /** Context length after this pass. */
  context: number;
}

export function passCost(pass: number, promptLen: number, cache: boolean): PassCost {
  const n = promptLen + pass;
  if (pass === 0) return { processed: promptLen, pairs: attentionPairs(promptLen, promptLen), context: n };
  return cache ? { processed: 1, pairs: attentionPairs(1, n), context: n } : { processed: n, pairs: attentionPairs(n, n), context: n };
}

export function totalCost(promptLen: number, generate: number, cache: boolean): { processed: number; pairs: number } {
  let processed = 0;
  let pairs = 0;
  for (let k = 0; k < generate; k++) {
    const c = passCost(k, promptLen, cache);
    processed += c.processed;
    pairs += c.pairs;
  }
  return { processed, pairs };
}

/* ---------------------------------------------------------------- step-able view */

export interface KvParams {
  promptLen: number;
  generate: number;
  cache: boolean;
  /** Sequences served together. */
  batch: number;
  /** Context window of the model, in tokens. */
  windowLen: number;
}

export interface KvState {
  /** Passes done (0 = nothing yet). */
  pass: number;
  /** Context length so far (prompt + generated). */
  context: number;
  /** Tokens computed in the last pass (the grid's "fresh" cells). */
  lastProcessed: number;
  processed: number;
  pairs: number;
}

export const KV_DEFAULTS: KvParams = { promptLen: 12, generate: 12, cache: true, batch: 1, windowLen: 32 };

export function kvFor(p: KvParams): StepAlgorithm<unknown, KvState> {
  return {
    init: () => ({ pass: 0, context: 0, lastProcessed: 0, processed: 0, pairs: 0 }),
    step(s) {
      if (s.pass >= p.generate) return s;
      const c = passCost(s.pass, p.promptLen, p.cache);
      return { pass: s.pass + 1, context: c.context, lastProcessed: c.processed, processed: s.processed + c.processed, pairs: s.pairs + c.pairs };
    },
    isDone: (s) => s.pass >= p.generate,
  };
}
