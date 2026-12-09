import { describe, expect, it } from "vitest";
import { KV_DEFAULTS, kvFor } from "./algo";

describe("llm-inference defaults", () => {
  it("fit inside the context window the grid draws", () => {
    expect(KV_DEFAULTS.promptLen + KV_DEFAULTS.generate - 1).toBeLessThanOrEqual(KV_DEFAULTS.windowLen);
  });
  it("run to completion in `generate` passes", () => {
    const a = kvFor(KV_DEFAULTS);
    let s = a.init({});
    let n = 0;
    while (!a.isDone!(s)) {
      s = a.step(s);
      n++;
    }
    expect(n).toBe(KV_DEFAULTS.generate);
  });
});
