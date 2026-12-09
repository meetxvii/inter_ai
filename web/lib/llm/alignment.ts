import type { StepAlgorithm } from "@/lib/engine/types";
import { softmax } from "./sampling";

/**
 * A toy "policy" for the training-and-alignment module: a softmax over six candidate replies to one
 * prompt. Small enough that every quantity (expectations, KL, the RLHF optimum) is exact, so the
 * three training stages and the objectives can be checked against closed forms.
 */

export const REPLIES = [
  { text: "Clear, correct answer", reward: 2 },
  { text: "Correct but rambling", reward: 1 },
  { text: "Short and curt", reward: 0 },
  { text: "Refuses to help", reward: -0.5 },
  { text: "Confident wrong answer", reward: -1 },
  { text: "Rude reply", reward: -2 },
] as const;

export const N = REPLIES.length;
export const REWARDS: number[] = REPLIES.map((r) => r.reward);

/** What the raw web looks like: messy, with plenty of unhelpful and rude replies. */
export const WEB_DIST = [0.1, 0.18, 0.24, 0.12, 0.2, 0.16];
/** Curated demonstrations: only helpful replies. */
export const DEMO_DIST = [0.65, 0.3, 0.05, 0, 0, 0];

export const logSoftmax = (theta: number[]): number[] => softmax(theta).map(Math.log);

export const expectedReward = (p: number[]): number => p.reduce((s, q, i) => s + q * REWARDS[i], 0);

/** KL(p || q) in nats. Infinite if p puts mass where q has none. */
export function kl(p: number[], q: number[]): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] <= 0) continue;
    if (q[i] <= 0) return Infinity;
    s += p[i] * Math.log(p[i] / q[i]);
  }
  return s;
}

export const entropyNats = (p: number[]): number => -p.reduce((s, q) => (q > 0 ? s + q * Math.log(q) : s), 0);

/** Cross-entropy step toward a target distribution (pretraining on WEB_DIST, SFT on DEMO_DIST). Gradient: pi - target. */
export function ceStep(theta: number[], target: number[], lr: number): number[] {
  const p = softmax(theta);
  return theta.map((t, i) => t - lr * (p[i] - target[i]));
}

/** Bradley-Terry preference probability that reply i beats reply j. */
export const prefProb = (i: number, j: number): number => 1 / (1 + Math.exp(-(REWARDS[i] - REWARDS[j])));

/** All 15 unordered pairs, labelled with soft preference probabilities (noisy, so DPO has a finite optimum). */
export const PAIRS: { i: number; j: number; q: number }[] = (() => {
  const out: { i: number; j: number; q: number }[] = [];
  for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) out.push({ i, j, q: prefProb(i, j) });
  return out;
})();

/** DPO loss: -sum q log sigma(z) + (1-q) log sigma(-z), z = beta[(log pi_i - log ref_i) - (log pi_j - log ref_j)]; averaged over pairs. */
export function dpoLoss(theta: number[], refLogp: number[], beta: number): number {
  const lp = logSoftmax(theta);
  let loss = 0;
  for (const { i, j, q } of PAIRS) {
    const z = beta * (lp[i] - refLogp[i] - (lp[j] - refLogp[j]));
    const ls = -Math.log1p(Math.exp(-z)); // log sigma(z)
    const lsn = -Math.log1p(Math.exp(z)); // log sigma(-z)
    loss -= q * ls + (1 - q) * lsn;
  }
  return loss / PAIRS.length;
}

/** Gradient of dpoLoss wrt theta. Since d log pi_k / d theta = e_k - pi, the pi terms cancel in z: dz/dtheta = beta (e_i - e_j). */
export function dpoGrad(theta: number[], refLogp: number[], beta: number): number[] {
  const lp = logSoftmax(theta);
  const g = new Array(N).fill(0);
  for (const { i, j, q } of PAIRS) {
    const z = beta * (lp[i] - refLogp[i] - (lp[j] - refLogp[j]));
    const dz = -(q - 1 / (1 + Math.exp(-z))); // dL/dz
    g[i] += dz * beta;
    g[j] -= dz * beta;
  }
  return g.map((v) => v / PAIRS.length);
}

/** Closed-form optimum of "maximise E[r] - beta KL(pi || ref)": pi* ∝ ref * exp(r / beta). */
export function rlhfOptimum(ref: number[], beta: number): number[] {
  const logits = ref.map((p, i) => Math.log(p) + REWARDS[i] / beta);
  return softmax(logits);
}

/** Chance a sample from `a` has strictly higher reward than an independent sample from `b` (ties count half). */
export function winRate(a: number[], b: number[]): number {
  let w = 0;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) w += a[i] * b[j] * (REWARDS[i] > REWARDS[j] ? 1 : REWARDS[i] === REWARDS[j] ? 0.5 : 0);
  return w;
}

/* ---------------------------------------------------------------- one trajectory through three stages */

export type Phase = "pretrain" | "sft" | "dpo";

export interface AlignParams {
  beta: number;
  lr: number;
  /** Steps per stage. */
  steps: number;
}

export interface AlignState {
  step: number;
  phase: Phase;
  theta: number[];
  /** Frozen reference for DPO: the SFT model's log-probabilities (set when DPO begins). */
  refLogp: number[];
  /** Reward and KL(pi || SFT policy) after each step, for the charts. */
  rewardTrail: number[];
  klTrail: number[];
}

export const ALIGN_DEFAULTS: AlignParams = { beta: 1, lr: 0.5, steps: 30 };

const phaseOf = (step: number, steps: number): Phase => (step < steps ? "pretrain" : step < 2 * steps ? "sft" : "dpo");

export function alignFor(p: AlignParams): StepAlgorithm<unknown, AlignState> {
  return {
    init: () => ({ step: 0, phase: "pretrain", theta: new Array(N).fill(0), refLogp: new Array(N).fill(0), rewardTrail: [], klTrail: [] }),
    step(s) {
      if (s.step >= 3 * p.steps) return s;
      const phase = phaseOf(s.step, p.steps);
      let theta = s.theta;
      let refLogp = s.refLogp;
      if (phase === "pretrain") theta = ceStep(theta, WEB_DIST, p.lr);
      else if (phase === "sft") theta = ceStep(theta, DEMO_DIST.map((d) => Math.max(d, 1e-3)), p.lr);
      else {
        if (s.phase !== "dpo" && s.step === 2 * p.steps) refLogp = logSoftmax(theta);
        const g = dpoGrad(theta, refLogp, p.beta);
        theta = theta.map((t, i) => t - p.lr * 4 * g[i]);
      }
      const probs = softmax(theta);
      const ref = phase === "dpo" ? refLogp.map(Math.exp) : probs;
      return {
        step: s.step + 1,
        phase,
        theta,
        refLogp,
        rewardTrail: [...s.rewardTrail, expectedReward(probs)],
        klTrail: [...s.klTrail, phase === "dpo" ? kl(probs, ref) : 0],
      };
    },
    isDone: (s) => s.step >= 3 * p.steps,
  };
}
