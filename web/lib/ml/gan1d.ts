/**
 * A 1-D GAN small enough to train exactly in the browser, for the GAN loss lab.
 * Generator G(z) = μ + σ·z; discriminator/critic logit h(x) = w₂x² + w₁x + w₀ (quadratic, so it can
 * see both location and spread). Real data N(μ*, σ*²). Fixed noise samples make runs deterministic.
 * Plain simultaneous-free alternating SGD (one D step, one G step) so gradient saturation shows.
 */
import { createRng } from "@/lib/engine/random";

export type GanLoss = "minimax" | "nonsat" | "lsgan" | "wgan" | "hinge";
export const GAN_LOSS_NAMES: Record<GanLoss, string> = {
  minimax: "Minimax (saturating)",
  nonsat: "Non-saturating",
  lsgan: "Least squares",
  wgan: "Wasserstein (clipped)",
  hinge: "Hinge",
};

const sig = (z: number) => 1 / (1 + Math.exp(-z));

/** dL_D/dh at a real and at a fake sample. */
function dDisc(loss: GanLoss, h: number, real: boolean): number {
  switch (loss) {
    case "minimax":
    case "nonsat":
      return real ? sig(h) - 1 : sig(h);
    case "lsgan":
      return real ? h - 1 : h;
    case "wgan":
      return real ? -1 : 1;
    case "hinge":
      return real ? (h < 1 ? -1 : 0) : h > -1 ? 1 : 0;
  }
}

/** dL_G/dh at a fake sample. */
export function dGen(loss: GanLoss, h: number): number {
  switch (loss) {
    case "minimax":
      return -sig(h); // L_G = log(1 − D(G(z)))
    case "nonsat":
      return sig(h) - 1; // L_G = −log D(G(z))
    case "lsgan":
      return h - 1;
    case "wgan":
    case "hinge":
      return -1; // L_G = −h(G(z))
  }
}

export interface GanRun {
  mu: number[];
  sigma: number[];
  /** Fréchet distance between the two Gaussians: (μ−μ*)² + (σ−σ*)². */
  fd: number[];
  /** |∂L_G/∂μ| per step. */
  gGrad: number[];
}

export function trainGan(loss: GanLoss, { steps = 600, lrD = 0.05, lrG = 0.05, mu0 = -2, sigma0 = 1.5, muReal = 2, sigmaReal = 0.5, seed = 3 } = {}): GanRun {
  const rng = createRng(seed);
  const B = 128;
  const zs = Array.from({ length: B }, () => rng.normal());
  const real = Array.from({ length: B }, () => muReal + sigmaReal * rng.normal());
  let mu = mu0;
  let sigma = sigma0;
  let w = [0, 0, 0]; // w2, w1, w0
  const clip = 0.5;
  const out: GanRun = { mu: [], sigma: [], fd: [], gGrad: [] };
  const h = (x: number) => w[0] * x * x + w[1] * x + w[2];
  for (let t = 0; t < steps; t++) {
    // discriminator step
    const g = [0, 0, 0];
    for (let i = 0; i < B; i++) {
      const xr = real[i];
      const xf = mu + sigma * zs[i];
      const dr = dDisc(loss, h(xr), true);
      const df = dDisc(loss, h(xf), false);
      g[0] += (dr * xr * xr + df * xf * xf) / B;
      g[1] += (dr * xr + df * xf) / B;
      g[2] += (dr + df) / B;
    }
    w = w.map((v, k) => v - lrD * g[k]);
    if (loss === "wgan") w = w.map((v) => Math.max(-clip, Math.min(clip, v)));
    // generator step
    let gmu = 0;
    let gsig = 0;
    for (let i = 0; i < B; i++) {
      const x = mu + sigma * zs[i];
      const dLdx = dGen(loss, h(x)) * (2 * w[0] * x + w[1]);
      gmu += dLdx / B;
      gsig += (dLdx * zs[i]) / B;
    }
    mu -= lrG * gmu;
    sigma = Math.max(0.05, sigma - lrG * gsig);
    out.mu.push(mu);
    out.sigma.push(sigma);
    out.fd.push((mu - muReal) ** 2 + (sigma - sigmaReal) ** 2);
    out.gGrad.push(Math.abs(gmu));
  }
  return out;
}
