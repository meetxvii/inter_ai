import { describe, expect, it } from "vitest";
import { orthogonal, runGru, runLstm, runRnn, runScalarRnn } from "./recurrent";

describe("recurrent experiments", () => {
  it("orthogonal matrices have orthonormal rows", () => {
    const Q = orthogonal(6, 2);
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) expect(Q[i].reduce((s, v, k) => s + v * Q[j][k], 0)).toBeCloseTo(i === j ? 1 : 0, 10);
  });

  it("linear RNN: the gradient through time shrinks like ρ^t below 1 and grows above", () => {
    const small = runRnn({ rho: 0.5, linear: true });
    const big = runRnn({ rho: 1.3, linear: true });
    expect(small.gradient[39 - 10] / small.gradient[39]).toBeCloseTo(0.5 ** 10, 6);
    expect(big.gradient[0]).toBeGreaterThan(big.gradient[39] * 1000);
  });

  it("memory of a pulse fades much faster with small ρ", () => {
    const fast = runRnn({ rho: 0.5 });
    const slow = runRnn({ rho: 0.95 });
    expect(fast.memory[30]).toBeLessThan(1e-6);
    expect(slow.memory[30]).toBeGreaterThan(0.05);
  });

  it("an LSTM with a large forget bias keeps the value for 30+ steps; a vanilla RNN loses it", () => {
    const lstm = runLstm({ forgetBias: 6 });
    expect(lstm.cell[35] / lstm.cell[4]).toBeGreaterThan(0.9);
    expect(runLstm({ forgetBias: 0 }).cell[35]).toBeLessThan(1e-6);
    expect(runGru({ keepBias: 6 }).hidden[35]).toBeGreaterThan(0.9 * runGru({ keepBias: 6 }).hidden[4]);
    expect(Math.abs(runScalarRnn({ w: 0.8 })[35])).toBeLessThan(0.01);
  });
});
