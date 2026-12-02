import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, topicSimilarity } from "./algo";

describe("skip-gram word2vec", () => {
  it("words from the same topic end up far more similar than words across topics", () => {
    let s = algo.init(DEFAULTS);
    const before = topicSimilarity(s.W);
    for (let i = 0; i < 40; i++) s = algo.step(s);
    const after = topicSimilarity(s.W);
    // "within" includes noun–verb pairs, which skip-gram doesn't make similar (they're contexts of
    // each other, not shared contexts), so the achievable gap is well below the noun-only one.
    expect(after.within - after.across).toBeGreaterThan(0.4);
    expect(after.within - after.across).toBeGreaterThan(before.within - before.across + 0.3);
  });

  it("the loss falls as training proceeds", () => {
    let s = algo.step(algo.init(DEFAULTS));
    const first = s.loss;
    for (let i = 0; i < 20; i++) s = algo.step(s);
    expect(s.loss).toBeLessThan(first);
  });
});
