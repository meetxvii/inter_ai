import { describe, expect, it } from "vitest";
import { deepStats } from "./deepstats";

const base = { depth: 12, width: 48, batch: 48, act: "relu" as const, batchNorm: false };

describe("deep activation statistics", () => {
  it("He init keeps ReLU activations at a stable scale; too-small init collapses them", () => {
    const he = deepStats({ ...base, init: "he" });
    expect(he[11].std / he[0].std).toBeGreaterThan(0.3);
    expect(he[11].std / he[0].std).toBeLessThan(3);
    const small = deepStats({ ...base, init: "small" });
    expect(small[11].std).toBeLessThan(1e-10);
  });

  it("zero init makes every unit identical (symmetry)", () => {
    const z = deepStats({ ...base, act: "tanh", init: "zeros" });
    expect(z[3].identicalUnits).toBe(47);
  });

  it("batch norm rescues a badly scaled init", () => {
    const bad = deepStats({ ...base, act: "tanh", init: "xavier", scale: 0.2 });
    const bn = deepStats({ ...base, act: "tanh", init: "xavier", scale: 0.2, batchNorm: true });
    expect(bad[11].std).toBeLessThan(1e-4);
    expect(bn[11].std).toBeGreaterThan(0.5);
  });
});
