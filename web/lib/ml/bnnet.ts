/**
 * Tiny ReLU MLP with optional batch normalisation, trained by plain mini-batch SGD on
 * binary cross-entropy. Used by the batch-norm loss lab to compare train-mode loss
 * (batch statistics) with eval-mode loss (running statistics). Pure: returns new params.
 */
import { createRng, type Rng } from "@/lib/engine/random";

export interface BnLayer {
  W: number[]; // [out][in]
  b: number[];
  gamma: number[];
  beta: number[];
  runMean: number[];
  runVar: number[];
}

export interface BnNet {
  hidden: BnLayer[];
  out: { W: number[]; b: number };
  bn: boolean;
  width: number;
}

const EPS = 1e-5;

export function makeBnNet(depth: number, width: number, bn: boolean, rng: Rng, scale = 1): BnNet {
  const hidden: BnLayer[] = [];
  let nIn = 2;
  for (let l = 0; l < depth; l++) {
    const sd = Math.sqrt(2 / nIn) * scale;
    hidden.push({
      W: Array.from({ length: width * nIn }, () => rng.normal() * sd),
      b: new Array(width).fill(0),
      gamma: new Array(width).fill(1),
      beta: new Array(width).fill(0),
      runMean: new Array(width).fill(0),
      runVar: new Array(width).fill(1),
    });
    nIn = width;
  }
  return { hidden, out: { W: Array.from({ length: width }, () => rng.normal() * Math.sqrt(1 / width)), b: 0 }, bn, width };
}

interface Cache {
  inputs: number[][][]; // per layer: batch × nIn
  zs: number[][][]; // pre-BN
  xhat: number[][][];
  sd: number[][];
  pre: number[][][]; // input to ReLU
  hTop: number[][];
}

/** Forward a batch. mode "train" uses batch statistics; "eval" uses running statistics. */
export function forwardBatch(net: BnNet, X: number[][], mode: "train" | "eval"): { logits: number[]; cache: Cache; batchStats: { mean: number[]; var: number[] }[] } {
  const B = X.length;
  let H = X;
  const cache: Cache = { inputs: [], zs: [], xhat: [], sd: [], pre: [], hTop: [] };
  const batchStats: { mean: number[]; var: number[] }[] = [];
  for (const L of net.hidden) {
    const nIn = H[0].length;
    const n = L.b.length;
    const Z = H.map((h) => Array.from({ length: n }, (_, i) => {
      let s = L.b[i];
      for (let j = 0; j < nIn; j++) s += L.W[i * nIn + j] * h[j];
      return s;
    }));
    cache.inputs.push(H);
    cache.zs.push(Z);
    let P = Z;
    if (net.bn) {
      const mean = new Array(n).fill(0);
      const v = new Array(n).fill(0);
      if (mode === "train") {
        for (let i = 0; i < n; i++) {
          for (let b = 0; b < B; b++) mean[i] += Z[b][i] / B;
          for (let b = 0; b < B; b++) v[i] += (Z[b][i] - mean[i]) ** 2 / B;
        }
      } else {
        for (let i = 0; i < n; i++) {
          mean[i] = L.runMean[i];
          v[i] = L.runVar[i];
        }
      }
      batchStats.push({ mean, var: v });
      const sd = v.map((x) => Math.sqrt(x + EPS));
      const xh = Z.map((z) => z.map((x, i) => (x - mean[i]) / sd[i]));
      cache.xhat.push(xh);
      cache.sd.push(sd);
      P = xh.map((x) => x.map((t, i) => L.gamma[i] * t + L.beta[i]));
    }
    cache.pre.push(P);
    H = P.map((p) => p.map((x) => (x > 0 ? x : 0)));
  }
  cache.hTop = H;
  const logits = H.map((h) => h.reduce((s, x, j) => s + net.out.W[j] * x, net.out.b));
  return { logits, cache, batchStats };
}

const sp = (z: number) => (z > 30 ? z : z < -30 ? Math.exp(z) : Math.log1p(Math.exp(z)));
const sig = (z: number) => 1 / (1 + Math.exp(-z));

/** Mean BCE of logits vs labels {0, 1}. */
export const bce = (logits: number[], y: number[]) => logits.reduce((s, z, i) => s + (y[i] === 1 ? sp(-z) : sp(z)), 0) / logits.length;

export interface BnGrads {
  hidden: { W: number[]; b: number[]; gamma: number[]; beta: number[] }[];
  out: { W: number[]; b: number };
}

/** Gradients of mean BCE for a train-mode forward pass (exact BN backward through the batch statistics). */
export function backwardBatch(net: BnNet, X: number[][], y: number[]): { loss: number; grads: BnGrads; batchStats: { mean: number[]; var: number[] }[] } {
  const { logits, cache, batchStats } = forwardBatch(net, X, "train");
  const B = X.length;
  const dLogit = logits.map((z, i) => (sig(z) - y[i]) / B);
  const outW = new Array(net.width).fill(0);
  let outB = 0;
  let dH = cache.hTop.map((h, b) => {
    h.forEach((x, j) => (outW[j] += dLogit[b] * x));
    outB += dLogit[b];
    return net.out.W.map((w) => w * dLogit[b]);
  });
  const hidden: BnGrads["hidden"] = net.hidden.map((L) => ({ W: new Array(L.W.length).fill(0), b: new Array(L.b.length).fill(0), gamma: new Array(L.b.length).fill(0), beta: new Array(L.b.length).fill(0) }));
  for (let l = net.hidden.length - 1; l >= 0; l--) {
    const L = net.hidden[l];
    const n = L.b.length;
    const P = cache.pre[l];
    const dP = dH.map((d, b) => d.map((v, i) => (P[b][i] > 0 ? v : 0)));
    let dZ = dP;
    if (net.bn) {
      const xh = cache.xhat[l];
      const sd = cache.sd[l];
      const g = hidden[l];
      dZ = dP.map(() => new Array(n).fill(0));
      for (let i = 0; i < n; i++) {
        let sumD = 0;
        let sumDX = 0;
        for (let b = 0; b < B; b++) {
          g.gamma[i] += dP[b][i] * xh[b][i];
          g.beta[i] += dP[b][i];
          const dxh = dP[b][i] * L.gamma[i];
          sumD += dxh;
          sumDX += dxh * xh[b][i];
        }
        for (let b = 0; b < B; b++) {
          const dxh = dP[b][i] * L.gamma[i];
          dZ[b][i] = (B * dxh - sumD - xh[b][i] * sumDX) / (B * sd[i]);
        }
      }
    }
    const Hin = cache.inputs[l];
    const nIn = Hin[0].length;
    const g = hidden[l];
    const dPrev = Hin.map(() => new Array(nIn).fill(0));
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < n; i++) {
        g.b[i] += dZ[b][i];
        for (let j = 0; j < nIn; j++) {
          g.W[i * nIn + j] += dZ[b][i] * Hin[b][j];
          dPrev[b][j] += L.W[i * nIn + j] * dZ[b][i];
        }
      }
    }
    dH = dPrev;
  }
  return { loss: bce(logits, y), grads: { hidden, out: { W: outW, b: outB } }, batchStats };
}

export interface TrainLog {
  /** Mean train-mode loss over the epoch's mini-batches. */
  trainMode: number[];
  /** Loss on the full training set in eval mode (running statistics). */
  evalMode: number[];
  testAcc: number;
  diverged: boolean;
}

export function trainBnNet(
  data: { x: number; y: number; label: 0 | 1 }[],
  test: { x: number; y: number; label: 0 | 1 }[],
  o: { depth: number; width: number; bn: boolean; lr: number; batch: number; epochs: number; seed: number; scale?: number },
): TrainLog {
  const rng = createRng(o.seed);
  let net = makeBnNet(o.depth, o.width, o.bn, rng, o.scale ?? 1);
  const X = data.map((p) => [p.x, p.y]);
  const Y = data.map((p) => p.label);
  const log: TrainLog = { trainMode: [], evalMode: [], testAcc: 0, diverged: false };
  for (let e = 0; e < o.epochs; e++) {
    const order = rng.shuffle(X.map((_, i) => i));
    let sum = 0;
    let count = 0;
    for (let s = 0; s + o.batch <= order.length; s += o.batch) {
      const idx = order.slice(s, s + o.batch);
      const { loss, grads, batchStats } = backwardBatch(net, idx.map((i) => X[i]), idx.map((i) => Y[i]));
      if (!Number.isFinite(loss)) {
        log.diverged = true;
        break;
      }
      sum += loss;
      count++;
      net = {
        ...net,
        hidden: net.hidden.map((L, l) => ({
          W: L.W.map((w, k) => w - o.lr * grads.hidden[l].W[k]),
          b: L.b.map((w, k) => w - o.lr * grads.hidden[l].b[k]),
          gamma: L.gamma.map((w, k) => w - o.lr * grads.hidden[l].gamma[k]),
          beta: L.beta.map((w, k) => w - o.lr * grads.hidden[l].beta[k]),
          runMean: net.bn ? L.runMean.map((m, k) => 0.9 * m + 0.1 * batchStats[l].mean[k]) : L.runMean,
          runVar: net.bn ? L.runVar.map((v, k) => 0.9 * v + 0.1 * batchStats[l].var[k] * (o.batch / Math.max(1, o.batch - 1))) : L.runVar,
        })),
        out: { W: net.out.W.map((w, k) => w - o.lr * grads.out.W[k]), b: net.out.b - o.lr * grads.out.b },
      };
    }
    if (log.diverged) break;
    log.trainMode.push(sum / Math.max(1, count));
    const ev = bce(forwardBatch(net, X, "eval").logits, Y);
    log.evalMode.push(Number.isFinite(ev) ? ev : NaN);
    if (!Number.isFinite(ev)) {
      log.diverged = true;
      break;
    }
  }
  const tl = forwardBatch(net, test.map((p) => [p.x, p.y]), "eval").logits;
  log.testAcc = tl.filter((z, i) => (z > 0 ? 1 : 0) === test[i].label).length / test.length;
  return log;
}
