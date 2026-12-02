/** A 1-D GAN: generator 1→16→16→1, discriminator 1→16→16→1 (sigmoid). One step = D update(s) + one G update. */
import { createRng, type Rng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { adamInit, adamStep, backward, forward, makeNet, output, zeroGrads, type AdamState, type Net } from "@/lib/ml/net";

export const TARGETS = {
  one: { name: "One bump", modes: [[1, 0.5]] },
  two: { name: "Two bumps", modes: [[-1.5, 0.3], [1.5, 0.3]] },
  three: { name: "Three bumps", modes: [[-2, 0.25], [0, 0.25], [2, 0.25]] },
} as const;
export type Target = keyof typeof TARGETS;

export const sampleReal = (t: Target, rng: Rng) => {
  const modes = TARGETS[t].modes;
  const [m, s] = modes[rng.int(modes.length)];
  return m + s * rng.normal();
};

export interface Params {
  target: Target;
  lr: number;
  dSteps: number;
  seed: number;
}

export interface State {
  params: Params;
  G: Net;
  D: Net;
  adamG: AdamState;
  adamD: AdamState;
  step: number;
  dLoss: number;
  gLoss: number;
  rngState: number;
  trail: Trail<{ step: number; d: number; g: number }> | null;
}

export const BATCH = 64;
export const MAX_STEPS = 3000;
export const DEFAULTS: Params = { target: "one", lr: 0.003, dSteps: 1, seed: 1 };
const EPS = 1e-7;

export const generate = (G: Net, z: number) => output(forward(G, [z]))[0];
export const discriminate = (D: Net, x: number) => output(forward(D, [x]))[0];

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const rng = createRng(params.seed);
    const G = makeNet([1, 16, 16, 1], ["leaky", "leaky", "linear"], rng);
    const D = makeNet([1, 16, 16, 1], ["leaky", "leaky", "sigmoid"], rng);
    return { params, G, D, adamG: adamInit(G), adamD: adamInit(D), step: 0, dLoss: NaN, gLoss: NaN, rngState: rng.state, trail: null };
  },
  step(s) {
    const rng = createRng(s.rngState);
    let { D, adamD } = s;
    let dLoss = 0;
    for (let k = 0; k < s.params.dSteps; k++) {
      const g = zeroGrads(D);
      dLoss = 0;
      for (let b = 0; b < BATCH; b++) {
        for (const [x, y] of [[sampleReal(s.params.target, rng), 1], [generate(s.G, rng.normal()), 0]] as const) {
          const c = forward(D, [x]);
          const p = Math.min(Math.max(output(c)[0], EPS), 1 - EPS);
          dLoss -= y ? Math.log(p) : Math.log(1 - p);
          backward(D, c, [(p - y) / (p * (1 - p))], g); // dL/dp for BCE
        }
      }
      ({ net: D, adam: adamD } = adamStep(D, g, adamD, s.params.lr, BATCH, 0, 0.5));
      dLoss /= 2 * BATCH;
    }
    // Generator: non-saturating loss −log D(G(z)); gradient flows through D into G.
    const gG = zeroGrads(s.G);
    const gD = zeroGrads(D); // discarded
    let gLoss = 0;
    for (let b = 0; b < BATCH; b++) {
      const cg = forward(s.G, [rng.normal()]);
      const x = output(cg)[0];
      const cd = forward(D, [x]);
      const p = Math.min(Math.max(output(cd)[0], EPS), 1 - EPS);
      gLoss -= Math.log(p);
      const dx = backward(D, cd, [-1 / p], gD)[0];
      backward(s.G, cg, [dx], gG);
    }
    const { net: G, adam: adamG } = adamStep(s.G, gG, s.adamG, s.params.lr, BATCH, 0, 0.5);
    const step = s.step + 1;
    gLoss /= BATCH;
    return { ...s, G, D, adamG, adamD, step, dLoss, gLoss, rngState: rng.state, trail: step % 5 === 0 ? pushTrail(s.trail, { step, d: dLoss, g: gLoss }) : s.trail };
  },
  isDone: (s) => s.step >= MAX_STEPS,
};
