/** Perceptron learning rule. One step = visit one training sample (in a shuffled epoch order). */
import { makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export interface Params {
  dataset: Dataset2D;
  noise: number;
  seed: number;
  lr: number;
}

export interface State {
  params: Params;
  train: LabeledPoint[];
  /** [w_x, w_y, b] */
  w: [number, number, number];
  order: number[];
  pos: number;
  epoch: number;
  mistakesThisEpoch: number;
  /** Index of the sample just visited, and whether it triggered an update. */
  last: { index: number; updated: boolean } | null;
  rngState: number;
  converged: boolean;
  trail: Trail<{ epoch: number; mistakes: number }> | null;
}

export const MAX_EPOCHS = 50;
export const DEFAULTS: Params = { dataset: "blobs", noise: 0.05, seed: 3, lr: 0.1 };

const sign = (p: LabeledPoint) => (p.label === 1 ? 1 : -1);
export const score = (w: State["w"], x: number, y: number) => w[0] * x + w[1] * y + w[2];

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const train = makeClassification2D(params.dataset, { n: 100, noise: params.noise, seed: params.seed + 40 });
    const rng = createRng(params.seed);
    return {
      params, train, w: [0, 0, 0], order: rng.shuffle(train.map((_, i) => i)), pos: 0, epoch: 0,
      mistakesThisEpoch: 0, last: null, rngState: rng.state, converged: false, trail: null,
    };
  },
  step(s) {
    const i = s.order[s.pos];
    const p = s.train[i];
    const y = sign(p);
    const wrong = y * score(s.w, p.x, p.y) <= 0;
    const w: State["w"] = wrong ? [s.w[0] + s.params.lr * y * p.x, s.w[1] + s.params.lr * y * p.y, s.w[2] + s.params.lr * y] : s.w;
    const mistakes = s.mistakesThisEpoch + (wrong ? 1 : 0);
    let { pos, epoch, order, rngState, trail } = s;
    let converged = false;
    let mistakesThisEpoch = mistakes;
    pos += 1;
    if (pos === s.order.length) {
      epoch += 1;
      trail = pushTrail(trail, { epoch, mistakes });
      converged = mistakes === 0;
      const rng = createRng(rngState);
      order = rng.shuffle(order);
      rngState = rng.state;
      pos = 0;
      mistakesThisEpoch = 0;
    }
    return { ...s, w, pos, epoch, order, rngState, trail, converged, mistakesThisEpoch, last: { index: i, updated: wrong } };
  },
  isDone: (s) => s.converged || s.epoch >= MAX_EPOCHS,
};
