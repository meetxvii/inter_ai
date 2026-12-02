/**
 * Plain vs residual deep MLPs (width 8) on 1-D regression, trained side by side with Adam.
 * Plain block: h = act(W h). Residual block: h = h + W2 · relu(W1 h).
 */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export const WIDTH = 8;
export type PlainAct = "tanh" | "relu";

export interface Params {
  depth: number;
  plainAct: PlainAct;
  lr: number;
  seed: number;
}

/** Flat parameter vectors with a layout description, so one Adam routine serves both nets. */
interface Model {
  p: number[];
  m: number[];
  v: number[];
  t: number;
}

export interface State {
  params: Params;
  xs: number[];
  ys: number[];
  plain: Model;
  resid: Model;
  step: number;
  plainLoss: number;
  residLoss: number;
  trail: Trail<{ step: number; plain: number; resid: number }>;
}

export const MAX_STEPS = 600;
export const DEFAULTS: Params = { depth: 20, plainAct: "tanh", lr: 0.01, seed: 1 };
const W = WIDTH;
const act = (a: PlainAct, z: number) => (a === "tanh" ? Math.tanh(z) : Math.max(0, z));
const dact = (a: PlainAct, z: number) => (a === "tanh" ? 1 - Math.tanh(z) ** 2 : z > 0 ? 1 : 0);

// Layout: in (W weights + W biases), blocks, out (W weights + 1 bias)
const plainSize = (L: number) => 2 * W + L * (W * W + W) + W + 1;
const residSize = (L: number) => 2 * W + L * 2 * W * W + W + 1;

function initModel(size: number, filler: (k: number) => number): Model {
  return { p: Array.from({ length: size }, (_, k) => filler(k)), m: new Array(size).fill(0), v: new Array(size).fill(0), t: 0 };
}

/** Returns prediction and, if dOut given, accumulates gradient into g. */
export function runPlain(p: number[], L: number, a: PlainAct, x: number, g?: number[], dOut = 0): number {
  const hs: number[][] = [];
  const zs: number[][] = [];
  let h = Array.from({ length: W }, (_, i) => p[i] * x + p[W + i]);
  hs.push(h);
  let off = 2 * W;
  for (let l = 0; l < L; l++) {
    const z = Array.from({ length: W }, (_, i) => {
      let s = p[off + W * W + i];
      for (let j = 0; j < W; j++) s += p[off + i * W + j] * h[j];
      return s;
    });
    zs.push(z);
    h = z.map((v) => act(a, v));
    hs.push(h);
    off += W * W + W;
  }
  const y = h.reduce((s, v, i) => s + p[off + i] * v, p[off + W]);
  if (g) {
    let dh = Array.from({ length: W }, (_, i) => dOut * p[off + i]);
    for (let i = 0; i < W; i++) g[off + i] += dOut * h[i];
    g[off + W] += dOut;
    for (let l = L - 1; l >= 0; l--) {
      off -= W * W + W;
      const dz = dh.map((d, i) => d * dact(a, zs[l][i]));
      const prev = hs[l];
      const next = new Array(W).fill(0);
      for (let i = 0; i < W; i++) {
        g[off + W * W + i] += dz[i];
        for (let j = 0; j < W; j++) {
          g[off + i * W + j] += dz[i] * prev[j];
          next[j] += p[off + i * W + j] * dz[i];
        }
      }
      dh = next;
    }
    for (let i = 0; i < W; i++) {
      g[i] += dh[i] * x;
      g[W + i] += dh[i];
    }
  }
  return y;
}

export function runResid(p: number[], L: number, x: number, g?: number[], dOut = 0): number {
  const hs: number[][] = [];
  const us: number[][] = [];
  let h = Array.from({ length: W }, (_, i) => p[i] * x + p[W + i]);
  let off = 2 * W;
  for (let l = 0; l < L; l++) {
    hs.push(h);
    const u = Array.from({ length: W }, (_, i) => {
      let s = 0;
      for (let j = 0; j < W; j++) s += p[off + i * W + j] * h[j];
      return s;
    });
    us.push(u);
    const r = u.map((v) => Math.max(0, v));
    h = h.map((v, i) => {
      let s = v;
      for (let j = 0; j < W; j++) s += p[off + W * W + i * W + j] * r[j];
      return s;
    });
    off += 2 * W * W;
  }
  const y = h.reduce((s, v, i) => s + p[off + i] * v, p[off + W]);
  if (g) {
    let dh = Array.from({ length: W }, (_, i) => dOut * p[off + i]);
    for (let i = 0; i < W; i++) g[off + i] += dOut * h[i];
    g[off + W] += dOut;
    for (let l = L - 1; l >= 0; l--) {
      off -= 2 * W * W;
      const r = us[l].map((v) => Math.max(0, v));
      const dr = new Array(W).fill(0);
      for (let i = 0; i < W; i++)
        for (let j = 0; j < W; j++) {
          g[off + W * W + i * W + j] += dh[i] * r[j];
          dr[j] += p[off + W * W + i * W + j] * dh[i];
        }
      const du = dr.map((d, j) => (us[l][j] > 0 ? d : 0));
      const next = dh.slice(); // the identity shortcut
      for (let i = 0; i < W; i++)
        for (let j = 0; j < W; j++) {
          g[off + i * W + j] += du[i] * hs[l][j];
          next[j] += p[off + i * W + j] * du[i];
        }
      dh = next;
    }
    for (let i = 0; i < W; i++) {
      g[i] += dh[i] * x;
      g[W + i] += dh[i];
    }
  }
  return y;
}

function adam(m: Model, g: number[], lr: number): Model {
  const t = m.t + 1;
  const M = m.m.map((v, k) => 0.9 * v + 0.1 * g[k]);
  const V = m.v.map((v, k) => 0.999 * v + 0.001 * g[k] * g[k]);
  const p = m.p.map((v, k) => v - (lr * (M[k] / (1 - 0.9 ** t))) / (Math.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8));
  return { p, m: M, v: V, t };
}

const mse = (f: (x: number) => number, xs: number[], ys: number[]) => xs.reduce((s, x, i) => s + (f(x) - ys[i]) ** 2, 0) / xs.length;

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const rng = createRng(params.seed);
    const L = params.depth;
    const xs = Array.from({ length: 40 }, (_, i) => -1 + (2 * i) / 39);
    const ys = xs.map((x) => Math.sin(3 * x) * 0.8);
    // Xavier-style init for the plain stack; residual branches start small (last layer scaled down).
    const plain = initModel(plainSize(L), () => rng.normal() / Math.sqrt(W));
    const resid = initModel(residSize(L), (k) => {
      const off = k - 2 * W;
      const inBlocks = off >= 0 && off < L * 2 * W * W;
      const secondHalf = inBlocks && off % (2 * W * W) >= W * W;
      return (rng.normal() * Math.sqrt(2 / W)) * (secondHalf ? 0.1 : 1);
    });
    const s = { params, xs, ys, plain, resid, step: 0 } as State;
    const pl = mse((x) => runPlain(plain.p, L, params.plainAct, x), xs, ys);
    const rl = mse((x) => runResid(resid.p, L, x), xs, ys);
    return { ...s, plainLoss: pl, residLoss: rl, trail: pushTrail(null, { step: 0, plain: pl, resid: rl }) };
  },
  step(s) {
    const L = s.params.depth;
    const gp = new Array(s.plain.p.length).fill(0);
    const gr = new Array(s.resid.p.length).fill(0);
    const n = s.xs.length;
    s.xs.forEach((x, i) => {
      runPlain(s.plain.p, L, s.params.plainAct, x, gp, (2 / n) * (runPlain(s.plain.p, L, s.params.plainAct, x) - s.ys[i]));
      runResid(s.resid.p, L, x, gr, (2 / n) * (runResid(s.resid.p, L, x) - s.ys[i]));
    });
    const plain = adam(s.plain, gp, s.params.lr);
    const resid = adam(s.resid, gr, s.params.lr);
    const step = s.step + 1;
    const plainLoss = mse((x) => runPlain(plain.p, L, s.params.plainAct, x), s.xs, s.ys);
    const residLoss = mse((x) => runResid(resid.p, L, x), s.xs, s.ys);
    return { ...s, plain, resid, step, plainLoss, residLoss, trail: pushTrail(s.trail, { step, plain: plainLoss, resid: residLoss }) };
  },
  isDone: (s) => s.step >= MAX_STEPS,
};

/** Gradient norm with respect to each block's input at initialisation (for the first panel). */
export function gradientProfile(params: Params): { plain: number[]; resid: number[] } {
  const s = algo.init(params);
  const L = params.depth;
  const probe = (run: (p: number[], g: number[]) => void, p: number[], blockSize: number) => {
    const g = new Array(p.length).fill(0);
    run(p, g);
    return Array.from({ length: L }, (_, l) => {
      let sum = 0;
      for (let k = 2 * W + l * blockSize; k < 2 * W + (l + 1) * blockSize; k++) sum += g[k] ** 2;
      return Math.sqrt(sum);
    });
  };
  const sumOver = (f: (x: number, g: number[]) => void) => (p: number[], g: number[]) => s.xs.forEach((x) => f(x, g));
  return {
    plain: probe(sumOver((x, g) => runPlain(s.plain.p, L, params.plainAct, x, g, 1)), s.plain.p, W * W + W),
    resid: probe(sumOver((x, g) => runResid(s.resid.p, L, x, g, 1)), s.resid.p, 2 * W * W),
  };
}
