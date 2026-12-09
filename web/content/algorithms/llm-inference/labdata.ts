import { MODEL_7B, attentionPairs, kvBytesPerToken, totalCost, type KvConfig } from "@/lib/llm/kvcache";

/** One request: a shared system prompt, a unique user message, then the answer. */
export const SHARED = 1000;
export const USER = 200;
export const GEN = 200;
/** KV-cache memory available for sequences, in bytes (20 GiB). */
export const BUDGET = 20 * 1024 ** 3;

export interface Policy {
  id: string;
  label: string;
  cache: boolean;
  config: KvConfig;
  /** The shared prompt's keys/values are computed once and reused by every request. */
  prefixShared: boolean;
}

export const POLICIES: Policy[] = [
  { id: "none", label: "No cache (recompute everything)", cache: false, config: MODEL_7B, prefixShared: false },
  { id: "kv", label: "KV cache", cache: true, config: MODEL_7B, prefixShared: false },
  { id: "gqa", label: "KV cache + grouped-query attention (8 KV heads)", cache: true, config: { ...MODEL_7B, kvHeads: 8 }, prefixShared: false },
  { id: "int8", label: "… + int8 KV values", cache: true, config: { ...MODEL_7B, kvHeads: 8, bytesPerValue: 1 }, prefixShared: false },
  { id: "prefix", label: "… + shared-prefix caching", cache: true, config: { ...MODEL_7B, kvHeads: 8, bytesPerValue: 1 }, prefixShared: true },
];

export interface PolicyScore {
  /** Tokens run through the network for one request. */
  processed: number;
  /** (query, key) pairs scored for one request, in millions. */
  pairsM: number;
  /** KV bytes per token (NaN = nothing stored). */
  bytesPerToken: number;
  /** Concurrent requests that fit in the KV budget (NaN = not memory-bound, nothing cached). */
  capacity: number;
}

export function scorePolicy(p: Policy): PolicyScore {
  const P = SHARED + USER;
  const bpt = p.cache ? kvBytesPerToken(p.config) : NaN;
  let processed: number;
  let pairs: number;
  if (p.prefixShared) {
    processed = USER + GEN - 1;
    pairs = attentionPairs(USER, P);
    for (let k = 1; k < GEN; k++) pairs += attentionPairs(1, P + k);
  } else {
    const t = totalCost(P, GEN, p.cache);
    processed = t.processed;
    pairs = t.pairs;
  }
  const perSeq = (P + GEN) * bpt;
  const capacity = !p.cache ? NaN : p.prefixShared ? Math.floor((BUDGET - SHARED * bpt) / ((USER + GEN) * bpt)) : Math.floor(BUDGET / perSeq);
  return { processed, pairsM: pairs / 1e6, bytesPerToken: bpt, capacity };
}
