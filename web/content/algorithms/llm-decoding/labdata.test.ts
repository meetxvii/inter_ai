import { describe, expect, it } from "vitest";
import { SAMPLERS, scoreSampler } from "./labdata";

const score = (id: string) => scoreSampler(SAMPLERS.find((s) => s.id === id)!.settings);

describe("decoding loss lab (numbers quoted in losses.ts)", () => {
  it("greedy decoding loops: few distinct bigrams, most 3-grams repeated", () => {
    const g = score("greedy");
    expect(g.distinct2).toBeCloseTo(0.125, 2);
    expect(g.repeat3).toBeCloseTo(0.87, 2);
  });
  it("temperature 0.5 beats greedy on diversity while having the lowest perplexity", () => {
    const t05 = score("t05");
    expect(t05.perplexity).toBeCloseTo(3.1, 1);
    expect(t05.distinct2).toBeCloseTo(0.65, 2);
    for (const id of ["greedy", "t10", "t20", "k3", "p08"]) expect(score(id).perplexity).toBeGreaterThan(t05.perplexity);
  });
  it("temperature 2.0 is the most diverse and by far the most surprising", () => {
    const t20 = score("t20");
    expect(t20.perplexity).toBeCloseTo(12.9, 1);
    expect(t20.distinct2).toBeCloseTo(0.91, 2);
    for (const id of ["greedy", "t05", "t10", "k3", "p08"]) expect(score(id).distinct2).toBeLessThan(t20.distinct2);
  });
  it("top-p 0.8 is more diverse than top-k 3 on this model", () => {
    expect(score("p08").distinct2).toBeGreaterThan(score("k3").distinct2);
  });
});
