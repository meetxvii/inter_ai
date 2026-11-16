/**
 * MLP + backprop, two step algorithms over one shared core:
 *   trainAlgo    "Train" tab: mini-batch SGD on a 2-D dataset
 *   inspectAlgo  "Inspect one step" tab: a 2-2-1 net, one sample, phase by phase
 * Both call backprop(), so the numbers shown in Inspect are the ones that train.
 *
 * Conventions: binary classification, sigmoid output + binary cross-entropy,
 * so the output delta is simply (ŷ − y). Weights are row-major [out][in].
 */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng, type Rng } from "@/lib/engine/random";
import type { StepAlgorithm } from "@/lib/engine/types";

// ---------------------------------------------------------------- core math

export type Activation = "tanh" | "relu" | "sigmoid";

export interface Layer {
  nIn: number;
  nOut: number;
  /** Row-major: W[j * nIn + i] is the weight from input i to unit j. */
  W: number[];
  b: number[];
}

export interface Net {
  layers: Layer[];
  /** Activation of hidden layers; the output layer is always sigmoid. */
  hidden: Activation;
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

const ACTIVATIONS: Record<Activation, { f: (z: number) => number; df: (z: number, a: number) => number }> = {
  tanh: { f: Math.tanh, df: (_z, a) => 1 - a * a },
  relu: { f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0) },
  sigmoid: { f: sigmoid, df: (_z, a) => a * (1 - a) },
};

/** He init for ReLU layers, LeCun (1/fan-in) otherwise. */
export function initNet(sizes: number[], hidden: Activation, rng: Rng, gain = 1): Net {
  const layers: Layer[] = [];
  for (let l = 1; l < sizes.length; l++) {
    const nIn = sizes[l - 1];
    const nOut = sizes[l];
    const isHidden = l < sizes.length - 1;
    const scale = gain * Math.sqrt((isHidden && hidden === "relu" ? 2 : 1) / nIn);
    layers.push({
      nIn,
      nOut,
      W: Array.from({ length: nOut * nIn }, () => rng.normal() * scale),
      b: new Array(nOut).fill(0),
    });
  }
  return { layers, hidden };
}

export interface ForwardPass {
  /** zs[l] = pre-activations of layer l */
  zs: number[][];
  /** as[0] = input; as[l + 1] = activations of layer l */
  as: number[][];
}

export function forward(net: Net, x: number[]): ForwardPass {
  const zs: number[][] = [];
  const as: number[][] = [x];
  net.layers.forEach((layer, l) => {
    const isOutput = l === net.layers.length - 1;
    const f = isOutput ? sigmoid : ACTIVATIONS[net.hidden].f;
    const aPrev = as[l];
    const z = new Array<number>(layer.nOut);
    const a = new Array<number>(layer.nOut);
    for (let j = 0; j < layer.nOut; j++) {
      let s = layer.b[j];
      for (let i = 0; i < layer.nIn; i++) s += layer.W[j * layer.nIn + i] * aPrev[i];
      z[j] = s;
      a[j] = f(s);
    }
    zs.push(z);
    as.push(a);
  });
  return { zs, as };
}

export function predict(net: Net, x: number, y: number): number {
  const { as } = forward(net, [x, y]);
  return as[as.length - 1][0];
}

const EPS = 1e-7;
export function bce(p: number, y: number): number {
  const q = Math.min(Math.max(p, EPS), 1 - EPS);
  return -(y * Math.log(q) + (1 - y) * Math.log(1 - q));
}

export interface SampleGrad extends ForwardPass {
  loss: number;
  /** deltas[l][j] = ∂L/∂z of unit j in layer l */
  deltas: number[][];
  dW: number[][];
  db: number[][];
}

/** Forward + backward for one sample (no regularisation). */
export function backprop(net: Net, x: number[], y: number): SampleGrad {
  const { zs, as } = forward(net, x);
  const L = net.layers.length;
  const yhat = as[L][0];
  const deltas: number[][] = new Array(L);
  const dW: number[][] = new Array(L);
  const db: number[][] = new Array(L);
  const df = ACTIVATIONS[net.hidden].df;

  deltas[L - 1] = [yhat - y]; // sigmoid + BCE
  for (let l = L - 1; l >= 0; l--) {
    const layer = net.layers[l];
    const aPrev = as[l];
    dW[l] = new Array(layer.nOut * layer.nIn);
    for (let j = 0; j < layer.nOut; j++) {
      for (let i = 0; i < layer.nIn; i++) dW[l][j * layer.nIn + i] = deltas[l][j] * aPrev[i];
    }
    db[l] = deltas[l].slice();
    if (l > 0) {
      // δ(l-1) = (Wᵀ δ(l)) ⊙ f′(z(l-1))
      const prev = new Array<number>(layer.nIn);
      for (let i = 0; i < layer.nIn; i++) {
        let s = 0;
        for (let j = 0; j < layer.nOut; j++) s += layer.W[j * layer.nIn + i] * deltas[l][j];
        prev[i] = s * df(zs[l - 1][i], as[l][i]);
      }
      deltas[l - 1] = prev;
    }
  }
  return { zs, as, loss: bce(yhat, y), deltas, dW, db };
}

/** Mean BCE over the batch + (l2/2)·Σw², and its gradient. */
export function batchLossAndGrads(net: Net, batch: LabeledPoint[], l2: number) {
  const dW = net.layers.map((layer) => new Array<number>(layer.W.length).fill(0));
  const db = net.layers.map((layer) => new Array<number>(layer.b.length).fill(0));
  let loss = 0;
  for (const p of batch) {
    const g = backprop(net, [p.x, p.y], p.label);
    loss += g.loss;
    g.dW.forEach((w, l) => w.forEach((v, k) => (dW[l][k] += v)));
    g.db.forEach((b, l) => b.forEach((v, k) => (db[l][k] += v)));
  }
  const n = batch.length;
  let penalty = 0;
  net.layers.forEach((layer, l) => {
    for (let k = 0; k < layer.W.length; k++) {
      dW[l][k] = dW[l][k] / n + l2 * layer.W[k];
      penalty += layer.W[k] * layer.W[k];
    }
    for (let k = 0; k < layer.b.length; k++) db[l][k] /= n;
  });
  return { loss: loss / n + (l2 / 2) * penalty, dW, db };
}

export function sgdUpdate(net: Net, dW: number[][], db: number[][], lr: number): Net {
  return {
    hidden: net.hidden,
    layers: net.layers.map((layer, l) => ({
      ...layer,
      W: layer.W.map((w, k) => w - lr * dW[l][k]),
      b: layer.b.map((b, k) => b - lr * db[l][k]),
    })),
  };
}

/** Data loss (no L2 term) and accuracy, so train and test are comparable. */
export function evaluate(net: Net, data: LabeledPoint[]) {
  let loss = 0;
  let correct = 0;
  for (const p of data) {
    const yhat = predict(net, p.x, p.y);
    loss += bce(yhat, p.label);
    if ((yhat >= 0.5 ? 1 : 0) === p.label) correct++;
  }
  return { loss: loss / data.length, accuracy: correct / data.length };
}

// ---------------------------------------------------------------- Train tab

export interface TrainParams {
  dataset: Dataset2D;
  /** points per split (train and test each) */
  n: number;
  noise: number;
  seed: number;
  hiddenLayers: number;
  width: number;
  activation: Activation;
  lr: number;
  batchSize: number;
  l2: number;
}

/** Persistent (structurally shared) list of loss samples for the chart: O(1) append keeps step() pure. */
export interface LossTrail {
  step: number;
  train: number;
  test: number;
  prev: LossTrail | null;
}

export interface TrainState {
  params: TrainParams;
  train: LabeledPoint[];
  test: LabeledPoint[];
  net: Net;
  step: number;
  epoch: number;
  order: number[];
  pos: number;
  rngState: number;
  trainLoss: number;
  testLoss: number;
  trainAcc: number;
  testAcc: number;
  trail: LossTrail;
}

export const DEFAULT_TRAIN: TrainParams = {
  dataset: "circles",
  n: 200,
  noise: 0.08,
  seed: 7,
  hiddenLayers: 1,
  width: 4,
  activation: "tanh",
  lr: 1,
  batchSize: 16,
  l2: 0,
};

/** Record every step early on, then progressively sparser, so the trail stays small. */
const shouldRecord = (step: number) => step < 1000 || step % Math.ceil(step / 1000) === 0;

export const trainAlgo: StepAlgorithm<TrainParams, TrainState> = {
  init(params) {
    const rng = createRng(params.seed);
    const train = makeClassification2D(params.dataset, { n: params.n, noise: params.noise, seed: params.seed });
    const test = makeClassification2D(params.dataset, { n: params.n, noise: params.noise, seed: params.seed + 1000 });
    const sizes = [2, ...new Array(params.hiddenLayers).fill(params.width), 1];
    const net = initNet(sizes, params.activation, rng);
    const order = rng.shuffle(train.map((_, i) => i));
    const tr = evaluate(net, train);
    const te = evaluate(net, test);
    return {
      params,
      train,
      test,
      net,
      step: 0,
      epoch: 0,
      order,
      pos: 0,
      rngState: rng.state,
      trainLoss: tr.loss,
      testLoss: te.loss,
      trainAcc: tr.accuracy,
      testAcc: te.accuracy,
      trail: { step: 0, train: tr.loss, test: te.loss, prev: null },
    };
  },

  step(s) {
    const { lr, l2 } = s.params;
    const bs = Math.min(s.params.batchSize, s.train.length);
    const batch = s.order.slice(s.pos, s.pos + bs).map((i) => s.train[i]);
    const { dW, db } = batchLossAndGrads(s.net, batch, l2);
    const net = sgdUpdate(s.net, dW, db, lr);

    let { order, pos, epoch, rngState } = s;
    pos += bs;
    if (pos >= s.train.length) {
      const rng = createRng(rngState);
      order = rng.shuffle(order);
      rngState = rng.state;
      pos = 0;
      epoch += 1;
    }

    const step = s.step + 1;
    const tr = evaluate(net, s.train);
    const te = evaluate(net, s.test);
    const trail = shouldRecord(step) ? { step, train: tr.loss, test: te.loss, prev: s.trail } : s.trail;
    return {
      ...s,
      net,
      step,
      epoch,
      order,
      pos,
      rngState,
      trainLoss: tr.loss,
      testLoss: te.loss,
      trainAcc: tr.accuracy,
      testAcc: te.accuracy,
      trail,
    };
  },

  isDone: (s) => !Number.isFinite(s.trainLoss) || s.net.layers.some((l) => l.W.some((w) => !Number.isFinite(w))),
};

export function trailToArray(trail: LossTrail): { step: number; train: number; test: number }[] {
  const out: { step: number; train: number; test: number }[] = [];
  for (let t: LossTrail | null = trail; t; t = t.prev) out.push({ step: t.step, train: t.train, test: t.test });
  return out.reverse();
}

// ---------------------------------------------------------------- Inspect tab

export const PHASES = ["forward-hidden", "forward-output", "loss", "backward-output", "backward-hidden", "update"] as const;
export type Phase = "ready" | (typeof PHASES)[number];

export interface InspectParams {
  seed: number;
  lr: number;
}

export interface InspectState {
  lr: number;
  /** The four XOR corners, visited in order. */
  samples: LabeledPoint[];
  sampleIndex: number;
  phase: Phase;
  /** Weights used for the current sample's forward/backward pass. */
  net: Net;
  /** Full forward/backward for the current sample; phase decides how much the UI reveals. */
  calc: SampleGrad;
  /** Set in the "update" phase. */
  updated?: { net: Net; lossAfter: number };
  updates: number;
}

const XOR_CORNERS: LabeledPoint[] = [
  { x: 0, y: 0, label: 0 },
  { x: 0, y: 1, label: 1 },
  { x: 1, y: 0, label: 1 },
  { x: 1, y: 1, label: 0 },
];

function sampleCalc(net: Net, p: LabeledPoint) {
  return backprop(net, [p.x, p.y], p.label);
}

export const inspectAlgo: StepAlgorithm<InspectParams, InspectState> = {
  init({ seed, lr }) {
    const net = initNet([2, 2, 1], "sigmoid", createRng(seed), 2.5);
    return {
      lr,
      samples: XOR_CORNERS,
      sampleIndex: 1,
      phase: "ready",
      net,
      calc: sampleCalc(net, XOR_CORNERS[1]),
      updates: 0,
    };
  },

  step(s) {
    switch (s.phase) {
      case "ready":
        return { ...s, phase: "forward-hidden" };
      case "update": {
        // Commit the update and move on to the next sample.
        const net = s.updated!.net;
        const sampleIndex = (s.sampleIndex + 1) % s.samples.length;
        return {
          ...s,
          net,
          sampleIndex,
          phase: "forward-hidden",
          calc: sampleCalc(net, s.samples[sampleIndex]),
          updated: undefined,
          updates: s.updates + 1,
        };
      }
      case "backward-hidden": {
        const net = sgdUpdate(s.net, s.calc.dW, s.calc.db, s.lr);
        const p = s.samples[s.sampleIndex];
        return { ...s, phase: "update", updated: { net, lossAfter: bce(predict(net, p.x, p.y), p.label) } };
      }
      default: {
        const next = PHASES[PHASES.indexOf(s.phase) + 1];
        return { ...s, phase: next };
      }
    }
  },
};
