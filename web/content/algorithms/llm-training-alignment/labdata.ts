import { softmax } from "@/lib/llm/sampling";
import { ALIGN_DEFAULTS, DEMO_DIST, N, REWARDS, WEB_DIST, ceStep, dpoGrad, entropyNats, expectedReward, kl, logSoftmax, winRate } from "@/lib/llm/alignment";

/** The SFT policy every row starts from: pretrain on web text, then fine-tune on demonstrations (same as the playground). */
export function sftPolicy(): number[] {
  let t = new Array(N).fill(0);
  for (let i = 0; i < ALIGN_DEFAULTS.steps; i++) t = ceStep(t, WEB_DIST, ALIGN_DEFAULTS.lr);
  for (let i = 0; i < ALIGN_DEFAULTS.steps; i++) t = ceStep(t, DEMO_DIST.map((d) => Math.max(d, 1e-3)), ALIGN_DEFAULTS.lr);
  return softmax(t);
}

export interface Objective {
  id: string;
  label: string;
  /** Returns the final policy. */
  train: (ref: number[]) => number[];
}

/** DPO by gradient descent on all 15 soft-labelled pairs. Step size ~ 1/beta^2 keeps every beta stable. */
export function trainDpo(ref: number[], beta: number, steps = 6000): number[] {
  const refLogp = ref.map(Math.log);
  let theta = logSoftmax(ref);
  const lr = 0.5 / (beta * beta);
  for (let i = 0; i < steps; i++) {
    const g = dpoGrad(theta, refLogp, beta);
    theta = theta.map((t, k) => t - lr * g[k]);
  }
  return softmax(theta);
}

export const OBJECTIVES: Objective[] = [
  { id: "sft", label: "SFT only (the reference)", train: (ref) => ref },
  { id: "dpo-2", label: "DPO, β = 2 (stay close)", train: (ref) => trainDpo(ref, 2) },
  { id: "dpo-05", label: "DPO, β = 0.5", train: (ref) => trainDpo(ref, 0.5) },
  { id: "dpo-01", label: "DPO, β = 0.1 (barely tied to the reference)", train: (ref) => trainDpo(ref, 0.1) },
  { id: "maxr", label: "Maximise reward, no KL term", train: () => REWARDS.map((r) => (r === Math.max(...REWARDS) ? 1 : 0)) },
];

export interface ObjectiveScore {
  reward: number;
  kl: number;
  entropy: number;
  winVsSft: number;
  badMass: number;
}

export function scoreObjective(o: Objective): { policy: number[]; score: ObjectiveScore } {
  const ref = sftPolicy();
  const p = o.train(ref);
  return {
    policy: p,
    score: {
      reward: expectedReward(p),
      kl: kl(p, ref),
      entropy: entropyNats(p),
      winVsSft: winRate(p, ref),
      badMass: p.reduce((s, q, i) => (REWARDS[i] < 0 ? s + q : s), 0),
    },
  };
}
