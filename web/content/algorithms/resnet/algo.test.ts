import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, gradientProfile, runPlain, runResid } from "./algo";

describe("ResNet vs plain", () => {
  it("both backward passes match finite differences", () => {
    const s = algo.init({ ...DEFAULTS, depth: 3 });
    for (const [run, p] of [[(q: number[], g?: number[], d = 0) => runPlain(q, 3, "tanh", 0.4, g, d), s.plain.p], [(q: number[], g?: number[], d = 0) => runResid(q, 3, 0.4, g, d), s.resid.p]] as const) {
      const g = new Array(p.length).fill(0);
      run(p, g, 1);
      for (const k of [0, 9, 20, 40, p.length - 3]) {
        const h = 1e-6;
        const up = p.map((v, i) => (i === k ? v + h : v));
        const dn = p.map((v, i) => (i === k ? v - h : v));
        expect(g[k]).toBeCloseTo((run(up) - run(dn)) / (2 * h), 5);
      }
    }
  });

  it("at depth 30 the gradient fades through the plain stack but not the residual one", () => {
    const { plain, resid } = gradientProfile({ ...DEFAULTS, depth: 30 });
    expect(plain[0] / plain[29]).toBeLessThan(0.1);
    expect(resid[0] / resid[29]).toBeGreaterThan(0.5);
  });

  it("deep residual nets out-train deep plain nets", () => {
    let s = algo.init({ ...DEFAULTS, depth: 30 });
    for (let i = 0; i < 250; i++) s = algo.step(s);
    expect(s.residLoss).toBeLessThan(s.plainLoss);
  });
});
