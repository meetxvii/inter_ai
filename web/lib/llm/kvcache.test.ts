import { describe, expect, it } from "vitest";
import { MODEL_7B, attentionPairs, kvBytesPerToken, kvFor, passCost, totalCost, KV_DEFAULTS } from "./kvcache";

describe("kv cache cost model", () => {
  it("attention pairs: causal triangle and single-query row", () => {
    expect(attentionPairs(4, 4)).toBe(10); // 1+2+3+4
    expect(attentionPairs(1, 7)).toBe(7);
    expect(attentionPairs(3, 10)).toBe(8 + 9 + 10); // new tokens at positions 8, 9, 10 attend to 8, 9, 10 keys
  });

  it("closed forms for tokens processed", () => {
    const P = 100;
    const G = 50;
    expect(totalCost(P, G, true).processed).toBe(P + G - 1);
    expect(totalCost(P, G, false).processed).toBe(G * P + (G * (G - 1)) / 2);
  });

  it("the first pass is the same prefill with or without a cache", () => {
    expect(passCost(0, 20, true)).toEqual(passCost(0, 20, false));
  });

  it("the cache never costs more, and the gap grows with generated length", () => {
    const gap = (G: number) => totalCost(64, G, false).processed - totalCost(64, G, true).processed;
    expect(gap(10)).toBeGreaterThan(0);
    expect(gap(100)).toBeGreaterThan(gap(10));
    expect(totalCost(64, 100, true).pairs).toBeLessThan(totalCost(64, 100, false).pairs);
  });

  it("kv bytes per token: 7B-like MHA fp16 is 0.5 MiB, GQA(8) is a quarter, int8 halves it again", () => {
    expect(kvBytesPerToken(MODEL_7B)).toBe(524288);
    expect(kvBytesPerToken({ ...MODEL_7B, kvHeads: 8 })).toBe(131072);
    expect(kvBytesPerToken({ ...MODEL_7B, kvHeads: 8, bytesPerValue: 1 })).toBe(65536);
  });
});

describe("kvFor (step-able)", () => {
  it("one step per pass, matching totalCost, and pure", () => {
    const a = kvFor(KV_DEFAULTS);
    const s0 = a.init({});
    const snap = JSON.stringify(s0);
    let s = a.step(s0);
    expect(JSON.stringify(s0)).toBe(snap);
    while (!a.isDone!(s)) s = a.step(s);
    const t = totalCost(KV_DEFAULTS.promptLen, KV_DEFAULTS.generate, true);
    expect(s.processed).toBe(t.processed);
    expect(s.pairs).toBe(t.pairs);
    expect(s.context).toBe(KV_DEFAULTS.promptLen + KV_DEFAULTS.generate - 1);
  });
});
