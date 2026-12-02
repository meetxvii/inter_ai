/**
 * A small dense network with per-layer activations and an Adam optimiser.
 * Used where a playground needs a trainable net beyond the MLP page:
 * regularisation, autoencoders/VAE, GANs. Pure: every update returns new params.
 */
import type { Rng } from "@/lib/engine/random";

export type Act = "linear" | "tanh" | "relu" | "sigmoid" | "leaky";

export interface Dense {
  nIn: number;
  nOut: number;
  W: number[]; // row-major [out][in]
  b: number[];
  act: Act;
}

export type Net = Dense[];

const sig = (z: number) => 1 / (1 + Math.exp(-z));

export function activate(act: Act, z: number): number {
  switch (act) {
    case "linear": return z;
    case "tanh": return Math.tanh(z);
    case "relu": return z > 0 ? z : 0;
    case "leaky": return z > 0 ? z : 0.1 * z;
    case "sigmoid": return sig(z);
  }
}

export function dActivate(act: Act, z: number, a: number): number {
  switch (act) {
    case "linear": return 1;
    case "tanh": return 1 - a * a;
    case "relu": return z > 0 ? 1 : 0;
    case "leaky": return z > 0 ? 1 : 0.1;
    case "sigmoid": return a * (1 - a);
  }
}

/** sizes [in, h1, …, out]; acts has one entry per layer. He init for (leaky) ReLU, Xavier otherwise. */
export function makeNet(sizes: number[], acts: Act[], rng: Rng): Net {
  return acts.map((act, l) => {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    const scale = Math.sqrt((act === "relu" || act === "leaky" ? 2 : 1) / nIn);
    return { nIn, nOut, act, W: Array.from({ length: nIn * nOut }, () => rng.normal() * scale), b: new Array(nOut).fill(0) };
  });
}

export interface Cache {
  as: number[][]; // as[0] = input, as[l+1] = output of layer l
  zs: number[][];
  /** Optional dropout masks per hidden layer output (scaled, 0 or 1/keep). */
  masks?: (number[] | null)[];
}

export function forward(net: Net, x: number[], masks?: (number[] | null)[]): Cache {
  const as = [x];
  const zs: number[][] = [];
  net.forEach((L, l) => {
    const prev = as[l];
    const z = new Array(L.nOut);
    const a = new Array(L.nOut);
    for (let j = 0; j < L.nOut; j++) {
      let s = L.b[j];
      for (let i = 0; i < L.nIn; i++) s += L.W[j * L.nIn + i] * prev[i];
      z[j] = s;
      a[j] = activate(L.act, s);
      const m = masks?.[l];
      if (m) a[j] *= m[j];
    }
    zs.push(z);
    as.push(a);
  });
  return { as, zs, masks };
}

export const output = (c: Cache) => c.as[c.as.length - 1];

export interface Grads {
  W: number[][];
  b: number[][];
}

export const zeroGrads = (net: Net): Grads => ({ W: net.map((L) => new Array(L.W.length).fill(0)), b: net.map((L) => new Array(L.b.length).fill(0)) });

/** Accumulates into `g` the gradient for one sample given dL/d(output); returns dL/d(input). */
export function backward(net: Net, c: Cache, dOut: number[], g: Grads): number[] {
  let delta = dOut.slice();
  for (let l = net.length - 1; l >= 0; l--) {
    const L = net[l];
    const m = c.masks?.[l];
    for (let j = 0; j < L.nOut; j++) {
      const a = c.as[l + 1][j];
      const keep = m ? m[j] : 1;
      // a = act(z)·mask → da/dz = act'(z)·mask (act' from the unmasked activation)
      const unmasked = keep ? a / keep : activate(L.act, c.zs[l][j]);
      delta[j] *= keep === 0 ? 0 : dActivate(L.act, c.zs[l][j], unmasked) * keep;
    }
    const prev = c.as[l];
    const dPrev = new Array(L.nIn).fill(0);
    for (let j = 0; j < L.nOut; j++) {
      g.b[l][j] += delta[j];
      for (let i = 0; i < L.nIn; i++) {
        g.W[l][j * L.nIn + i] += delta[j] * prev[i];
        dPrev[i] += L.W[j * L.nIn + i] * delta[j];
      }
    }
    delta = dPrev;
  }
  return delta;
}

export interface AdamState {
  t: number;
  mW: number[][];
  vW: number[][];
  mb: number[][];
  vb: number[][];
}

export const adamInit = (net: Net): AdamState => {
  const z = zeroGrads(net);
  const z2 = zeroGrads(net);
  return { t: 0, mW: z.W, vW: z2.W, mb: z.b, vb: z2.b };
};

/** One Adam step with gradients averaged over `n` samples, optional L2 on weights. */
export function adamStep(net: Net, g: Grads, s: AdamState, lr: number, n = 1, l2 = 0, b1 = 0.9, b2 = 0.999): { net: Net; adam: AdamState } {
  const t = s.t + 1;
  const c1 = 1 - b1 ** t;
  const c2 = 1 - b2 ** t;
  const upd = (p: number[], gr: number[], m: number[], v: number[], decay: boolean) => {
    const P = p.slice(), M = m.slice(), V = v.slice();
    for (let k = 0; k < p.length; k++) {
      const gk = gr[k] / n + (decay ? l2 * p[k] : 0);
      M[k] = b1 * M[k] + (1 - b1) * gk;
      V[k] = b2 * V[k] + (1 - b2) * gk * gk;
      P[k] -= (lr * (M[k] / c1)) / (Math.sqrt(V[k] / c2) + 1e-8);
    }
    return [P, M, V];
  };
  const mW: number[][] = [], vW: number[][] = [], mb: number[][] = [], vb: number[][] = [];
  const next = net.map((L, l) => {
    const [W, m1, v1] = upd(L.W, g.W[l], s.mW[l], s.vW[l], true);
    const [b, m2, v2] = upd(L.b, g.b[l], s.mb[l], s.vb[l], false);
    mW.push(m1); vW.push(v1); mb.push(m2); vb.push(v2);
    return { ...L, W, b };
  });
  return { net: next, adam: { t, mW, vW, mb, vb } };
}
