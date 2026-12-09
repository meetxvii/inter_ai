import { describe, expect, it } from "vitest";
import { DEFAULTS, decodeFor, lm } from "./algo";

describe("decoding module defaults", () => {
  it("start from a word in the vocabulary and stop at maxTokens", () => {
    expect(lm.vocab).toContain(DEFAULTS.start);
    const a = decodeFor(DEFAULTS);
    let s = a.init({});
    let steps = 0;
    while (!a.isDone!(s)) {
      s = a.step(s);
      steps++;
    }
    expect(steps).toBe(DEFAULTS.maxTokens);
    expect(s.tokens).toHaveLength(DEFAULTS.maxTokens + 1);
  });
});
