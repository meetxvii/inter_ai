import { describe, expect, it } from "vitest";
import { approximate, frob, jacobiEigen, loraParams, makeDelta, matmul, relativeError, transpose } from "./lora";

describe("jacobiEigen", () => {
  it("diagonalises a symmetric matrix: A v = lambda v and orthonormal vectors", () => {
    const a = [
      [4, 1, 0.5],
      [1, 3, 0.2],
      [0.5, 0.2, 2],
    ];
    const { values, vectors } = jacobiEigen(a);
    const av = matmul(a, vectors);
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) expect(av[i][j]).toBeCloseTo(values[j] * vectors[i][j], 8);
    const vtv = matmul(transpose(vectors), vectors);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(vtv[i][j]).toBeCloseTo(i === j ? 1 : 0, 8);
    expect(values[0]).toBeGreaterThanOrEqual(values[1]);
  });
});

describe("LoRA rank vs error", () => {
  const l = makeDelta(8, 2, 0.15, 5);

  it("singular values are non-negative, descending, and match the Frobenius norm", () => {
    for (let i = 1; i < l.sigma.length; i++) expect(l.sigma[i]).toBeLessThanOrEqual(l.sigma[i - 1] + 1e-9);
    expect(Math.sqrt(l.sigma.reduce((s, x) => s + x * x, 0))).toBeCloseTo(frob(l.delta), 6);
  });

  it("Eckart-Young: error at rank r equals the tail of the singular values", () => {
    const total = Math.sqrt(l.sigma.reduce((s, x) => s + x * x, 0));
    for (const r of [1, 2, 4, 7]) {
      const tail = Math.sqrt(l.sigma.slice(r).reduce((s, x) => s + x * x, 0));
      expect(relativeError(l, r)).toBeCloseTo(tail / total, 6);
    }
  });

  it("error falls with rank, hits zero at full rank, and a rank-2 update is mostly captured by r=2", () => {
    const errs = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((r) => relativeError(l, r));
    expect(errs[0]).toBeCloseTo(1);
    for (let r = 1; r < errs.length; r++) expect(errs[r]).toBeLessThanOrEqual(errs[r - 1] + 1e-9);
    expect(errs[8]).toBeCloseTo(0, 6);
    expect(errs[2]).toBeLessThan(0.3);
  });

  it("the approximation has rank <= r (its singular values beyond r vanish)", () => {
    const a1 = approximate(l, 1);
    const { values } = jacobiEigen(matmul(transpose(a1), a1));
    expect(values[1]).toBeCloseTo(0, 8);
  });

  it("parameter count is 2dr versus d^2", () => {
    expect(loraParams(4096, 8)).toBe(65_536);
    expect(4096 * 4096).toBe(16_777_216);
  });
});
