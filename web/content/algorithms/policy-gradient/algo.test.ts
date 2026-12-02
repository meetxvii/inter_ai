import { describe, expect, it } from "vitest";
import { trailToArray } from "@/lib/engine/trail";
import { DEFAULTS, algo, gradLogPi, softmax } from "./algo";

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

describe("REINFORCE", () => {
  it("∇ log softmax matches finite differences", () => {
    const logits = [0.3, -1.2, 0.8, 0.1];
    const g = gradLogPi(logits, 2);
    logits.forEach((_, k) => {
      const h = 1e-6;
      const up = logits.map((v, i) => (i === k ? v + h : v));
      const dn = logits.map((v, i) => (i === k ? v - h : v));
      expect(g[k]).toBeCloseTo((Math.log(softmax(up)[2]) - Math.log(softmax(dn)[2])) / (2 * h), 6);
    });
  });

  it("the average return improves with training", () => {
    let s = algo.init(DEFAULTS);
    while (!algo.isDone!(s)) s = algo.step(s);
    const rets = trailToArray(s.trail).map((t) => t.ret);
    expect(mean(rets.slice(-100))).toBeGreaterThan(mean(rets.slice(0, 20)) + 0.2);
    expect(mean(rets.slice(-100))).toBeGreaterThan(0.75); // optimal is 1 − 4·0.04 = 0.84
  });
});
