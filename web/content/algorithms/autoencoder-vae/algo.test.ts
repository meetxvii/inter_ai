import { describe, expect, it } from "vitest";
import { createRng } from "@/lib/engine/random";
import { makeNet, zeroGrads, type Net } from "@/lib/ml/net";
import { DEFAULTS, algo, decode, sampleLossAndGrads } from "./algo";

describe("autoencoder / VAE", () => {
  it("VAE gradients (reparameterisation + KL) match finite differences", () => {
    const rng = createRng(4);
    const enc = makeNet([2, 5, 2], ["tanh", "linear"], rng);
    const dec = makeNet([1, 5, 2], ["tanh", "linear"], rng);
    const p = { x: 0.6, y: -0.3 };
    const loss = (e: Net) => {
      const r = sampleLossAndGrads(e, dec, p, "vae", 0.3, 0.7, zeroGrads(e), zeroGrads(dec));
      return r.recon + 0.3 * r.kl;
    };
    const gE = zeroGrads(enc);
    sampleLossAndGrads(enc, dec, p, "vae", 0.3, 0.7, gE, zeroGrads(dec));
    enc.forEach((L, l) =>
      L.W.forEach((_, k) => {
        const h = 1e-6;
        const up = enc.map((M, m) => (m === l ? { ...M, W: M.W.map((w, q) => (q === k ? w + h : w)) } : M));
        const dn = enc.map((M, m) => (m === l ? { ...M, W: M.W.map((w, q) => (q === k ? w - h : w)) } : M));
        expect(gE.W[l][k]).toBeCloseTo((loss(up) - loss(dn)) / (2 * h), 5);
      }),
    );
  });

  it("the autoencoder learns to reconstruct the circle through one number", () => {
    let s = algo.init(DEFAULTS);
    for (let i = 0; i < 700; i++) s = algo.step(s);
    expect(s.recon).toBeLessThan(0.05);
  });

  it("VAE samples from the prior land near the data", () => {
    let s = algo.init({ ...DEFAULTS, mode: "vae", beta: 0.02 });
    for (let i = 0; i < 900; i++) s = algo.step(s);
    const rng = createRng(9);
    const radii = Array.from({ length: 200 }, () => Math.hypot(...decode(s.dec, rng.normal())));
    const mean = radii.reduce((a, b) => a + b, 0) / radii.length;
    expect(Math.abs(mean - 1)).toBeLessThan(0.2);
  });
});
