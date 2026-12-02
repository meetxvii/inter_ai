import { describe, expect, it } from "vitest";
import { createRng } from "@/lib/engine/random";
import { DEFAULTS, algo, discriminate, generate } from "./algo";

describe("GAN", () => {
  it("the generator learns the mean and spread of a single bump", () => {
    let s = algo.init(DEFAULTS);
    for (let i = 0; i < 1500; i++) s = algo.step(s);
    const rng = createRng(2);
    const xs = Array.from({ length: 2000 }, () => generate(s.G, rng.normal()));
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    const sd = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length);
    expect(Math.abs(mean - 1)).toBeLessThan(0.25);
    expect(sd).toBeGreaterThan(0.2);
    expect(sd).toBeLessThan(0.9);
  });

  it("near equilibrium the discriminator is unsure (D ≈ 0.5) where the data lives", () => {
    let s = algo.init(DEFAULTS);
    for (let i = 0; i < 1500; i++) s = algo.step(s);
    expect(Math.abs(discriminate(s.D, 1) - 0.5)).toBeLessThan(0.2);
  });
});
