import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, type Params } from "./algo";

const grow = (o: Partial<Params>, n: number) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  for (let i = 0; i < n; i++) s = algo.step(s);
  return s;
};

describe("random forest", () => {
  it("a forest beats one fully grown tree on noisy moons", () => {
    const s = grow({}, 40);
    expect(s.testAcc).toBeGreaterThan(s.singleTreeAcc);
  });

  it("out-of-bag accuracy is a fair estimate of test accuracy", () => {
    const s = grow({}, 40);
    expect(s.oobAcc).not.toBeNull();
    expect(Math.abs(s.oobAcc! - s.testAcc)).toBeLessThan(0.08);
  });

  it("without bootstrap or random features every tree is identical", () => {
    const s = grow({ bootstrap: false, randomFeature: false }, 3);
    expect(JSON.stringify(s.trees[1].nodes)).toBe(JSON.stringify(s.trees[0].nodes));
    expect(s.oobAcc).toBeNull();
  });

  it("is deterministic and pure", () => {
    const s0 = algo.init(DEFAULTS);
    const a = algo.step(s0);
    const b = algo.step(s0);
    expect(JSON.stringify(a.trees)).toBe(JSON.stringify(b.trees));
    expect(s0.trees).toHaveLength(0);
  });
});
