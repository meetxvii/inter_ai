import { describe, expect, it } from "vitest";
import { makeCorrelated } from "@/lib/datasets/unlabeled2d";
import { fitPca, pc1Angle, projectedVariance, reconstructionError, standardise } from "./algo";

describe("PCA", () => {
  const data = makeCorrelated({ n: 400, angle: Math.PI / 5, major: 0.6, minor: 0.15, seed: 3 });
  const p = fitPca(data);

  it("eigenvectors are orthonormal and satisfy Σv = λv", () => {
    const [v1, v2] = p.vectors;
    expect(Math.hypot(v1.x, v1.y)).toBeCloseTo(1);
    expect(v1.x * v2.x + v1.y * v2.y).toBeCloseTo(0);
    for (const [k, v] of p.vectors.entries()) {
      expect(p.cov[0][0] * v.x + p.cov[0][1] * v.y).toBeCloseTo(p.values[k] * v.x, 10);
      expect(p.cov[1][0] * v.x + p.cov[1][1] * v.y).toBeCloseTo(p.values[k] * v.y, 10);
    }
    expect(p.values[0] + p.values[1]).toBeCloseTo(p.total);
  });

  it("finds the generating direction, and projected variance peaks there", () => {
    expect(pc1Angle(p)).toBeCloseTo(Math.PI / 5, 1);
    const best = projectedVariance(p, pc1Angle(p));
    for (let t = 0; t < Math.PI; t += 0.05) expect(projectedVariance(p, t)).toBeLessThanOrEqual(best + 1e-12);
    expect(best).toBeCloseTo(p.values[0]);
  });

  it("variance kept + reconstruction error = total variance, at any angle", () => {
    for (const t of [0, 0.4, 1.3, 2.9]) expect(projectedVariance(p, t) + reconstructionError(data, p, t)).toBeCloseTo(p.total, 10);
  });

  it("rescaling a feature moves PC1; standardising removes the unit effect", () => {
    const round = makeCorrelated({ n: 400, angle: 0.3, major: 0.3, minor: 0.25, seed: 4 });
    const stretched = round.map((q) => ({ x: q.x * 3, y: q.y }));
    expect(Math.abs(Math.cos(pc1Angle(fitPca(stretched))))).toBeGreaterThan(0.98); // PC1 ≈ the x axis
    const s = fitPca(standardise(stretched));
    expect(s.cov[0][0]).toBeCloseTo(s.cov[1][1], 10); // equal variances after standardising
  });
});
