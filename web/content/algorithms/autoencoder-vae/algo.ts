/**
 * Autoencoder / VAE with a 1-D latent on 2-D data. Encoder 2→16→(1 or 2), decoder 1→16→2.
 * One step = one full-batch Adam update of both networks.
 */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { adamInit, adamStep, backward, forward, makeNet, output, zeroGrads, type AdamState, type Net } from "@/lib/ml/net";

export const SHAPES = { circle: "Circle", spiral: "Spiral", moons: "Two moons" } as const;
export type Shape = keyof typeof SHAPES;

export function makeShape(shape: Shape, n: number, seed: number): { x: number; y: number }[] {
  const rng = createRng(seed);
  return Array.from({ length: n }, (_, i) => {
    const u = rng.next();
    let x: number, y: number;
    if (shape === "circle") {
      x = Math.cos(2 * Math.PI * u);
      y = Math.sin(2 * Math.PI * u);
    } else if (shape === "spiral") {
      const t = 0.5 + 2.6 * Math.PI * u;
      x = (t / 9) * Math.cos(t);
      y = (t / 9) * Math.sin(t);
    } else {
      const a = Math.PI * u;
      [x, y] = i % 2 ? [Math.cos(a) - 0.5, Math.sin(a) - 0.2] : [0.5 - Math.cos(a), -Math.sin(a) + 0.2];
    }
    return { x: x + rng.normal() * 0.03, y: y + rng.normal() * 0.03 };
  });
}

export interface Params {
  shape: Shape;
  mode: "ae" | "vae";
  beta: number;
  lr: number;
  seed: number;
}

export interface State {
  params: Params;
  data: { x: number; y: number }[];
  enc: Net;
  dec: Net;
  adamE: AdamState;
  adamD: AdamState;
  step: number;
  recon: number;
  kl: number;
  rngState: number;
  trail: Trail<{ step: number; recon: number; kl: number }>;
}

export const MAX_STEPS = 1500;
export const DEFAULTS: Params = { shape: "circle", mode: "ae", beta: 0.02, lr: 0.01, seed: 1 };

export const encode = (enc: Net, p: { x: number; y: number }) => output(forward(enc, [p.x, p.y]));
export const decode = (dec: Net, z: number) => output(forward(dec, [z]));

/** Loss (recon + β·KL for the VAE) and gradients for one sample; eps is the reparameterisation noise. */
export function sampleLossAndGrads(enc: Net, dec: Net, p: { x: number; y: number }, mode: "ae" | "vae", beta: number, eps: number, gE: ReturnType<typeof zeroGrads>, gD: ReturnType<typeof zeroGrads>) {
  const ce = forward(enc, [p.x, p.y]);
  const [mu, logvar] = output(ce);
  const sigma = mode === "vae" ? Math.exp(0.5 * logvar) : 0;
  const z = mu + sigma * eps;
  const cd = forward(dec, [z]);
  const [rx, ry] = output(cd);
  const recon = (rx - p.x) ** 2 + (ry - p.y) ** 2;
  const dz = backward(dec, cd, [2 * (rx - p.x), 2 * (ry - p.y)], gD)[0];
  if (mode === "ae") {
    backward(enc, ce, [dz], gE);
    return { recon, kl: 0 };
  }
  const kl = 0.5 * (mu * mu + Math.exp(logvar) - logvar - 1);
  const dMu = dz + beta * mu;
  const dLogvar = dz * 0.5 * sigma * eps + beta * 0.5 * (Math.exp(logvar) - 1);
  backward(enc, ce, [dMu, dLogvar], gE);
  return { recon, kl };
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const rng = createRng(params.seed);
    const enc = makeNet([2, 16, params.mode === "vae" ? 2 : 1], ["tanh", "linear"], rng);
    const dec = makeNet([1, 16, 2], ["tanh", "linear"], rng);
    const data = makeShape(params.shape, 160, params.seed + 3);
    return {
      params, data, enc, dec, adamE: adamInit(enc), adamD: adamInit(dec), step: 0, recon: NaN, kl: 0,
      rngState: rng.state, trail: pushTrail(null, { step: 0, recon: NaN, kl: 0 }),
    };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const gE = zeroGrads(s.enc);
    const gD = zeroGrads(s.dec);
    let recon = 0;
    let kl = 0;
    for (const p of s.data) {
      const r = sampleLossAndGrads(s.enc, s.dec, p, s.params.mode, s.params.beta, s.params.mode === "vae" ? rng.normal() : 0, gE, gD);
      recon += r.recon;
      kl += r.kl;
    }
    const n = s.data.length;
    const e = adamStep(s.enc, gE, s.adamE, s.params.lr, n);
    const d = adamStep(s.dec, gD, s.adamD, s.params.lr, n);
    const step = s.step + 1;
    return { ...s, enc: e.net, adamE: e.adam, dec: d.net, adamD: d.adam, step, recon: recon / n, kl: kl / n, rngState: rng.state, trail: pushTrail(s.trail, { step, recon: recon / n, kl: kl / n }) };
  },
  isDone: (s) => s.step >= MAX_STEPS,
};
