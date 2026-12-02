import { describe, expect, it } from "vitest";
import { ALPHA_BAR, DEFAULTS, T, algo, nearestDistance, noised, trainingData } from "./algo";

const sample = (o: Partial<typeof DEFAULTS>) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
};
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

describe("diffusion", () => {
  it("the forward process ends near a standard Gaussian", () => {
    expect(ALPHA_BAR[T - 1]).toBeLessThan(0.01);
    const xs = noised(trainingData("moons"), T - 1, 3).flat();
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    const variance = xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length;
    expect(Math.abs(mean)).toBeLessThan(0.15);
    expect(Math.abs(variance - 1)).toBeLessThan(0.2);
  });

  it("with the exact denoiser, samples land on training points (memorisation), for both samplers", () => {
    for (const sampler of ["ddim", "ddpm"] as const) {
      const s = sample({ sampler });
      // "On a training point" relative to how far apart the training points themselves are.
      const spacing = median(s.data.map((p, i) => nearestDistance(s.data.filter((_, j) => j !== i), p)));
      expect(median(s.samples.map((p) => nearestDistance(s.data, p)))).toBeLessThan(0.5 * spacing);
    }
  });

  it("smoothing the denoiser produces samples between training points", () => {
    const sharp = sample({ smoothing: 1 });
    const smooth = sample({ smoothing: 4 });
    expect(median(smooth.samples.map((p) => nearestDistance(smooth.data, p)))).toBeGreaterThan(median(sharp.samples.map((p) => nearestDistance(sharp.data, p))));
  });
});
