/**
 * Exact consequences of a per-attempt validity rate. The rate itself is an INPUT (measure it on your own
 * prompts); nothing here claims to know how often a particular model gets JSON right.
 *
 * Model: each attempt independently yields a valid object with probability s. A retry re-sends the prompt,
 * every earlier bad reply and the validator's feedback, so attempt i (from 0) costs
 *   T0 + i (T1 + TF) + T1   tokens
 * (prompt, i earlier replies with feedback, the new reply).
 */

export interface Assumptions {
  /** Probability that one attempt, raw, is valid JSON that satisfies the schema. */
  p: number;
  /** Share of the failures that are cosmetic (code fences, chatty prose) and fixable by a tolerant parser. */
  cosmetic: number;
}

export const DEFAULT_ASSUMPTIONS: Assumptions = { p: 0.8, cosmetic: 0.5 };

/** Prompt, reply and feedback sizes in tokens. */
export const T0 = 500;
export const T1 = 100;
export const TF = 40;

export interface Policy {
  id: string;
  label: string;
  /** Does the pipeline validate at all? If not, bad outputs pass silently. */
  validates: boolean;
  /** Retries after the first attempt. */
  retries: number;
  tolerant: boolean;
  /** Schema-constrained decoding: the output is valid by construction. */
  constrained?: boolean;
}

export const POLICIES: Policy[] = [
  { id: "none", label: "Trust the reply (no validation)", validates: false, retries: 0, tolerant: false },
  { id: "fail", label: "Validate, fail closed (no retry)", validates: true, retries: 0, tolerant: false },
  { id: "retry1", label: "Validate + 1 retry with feedback", validates: true, retries: 1, tolerant: false },
  { id: "retry3", label: "Validate + 3 retries with feedback", validates: true, retries: 3, tolerant: false },
  { id: "tolerant", label: "Tolerant parser + 2 retries", validates: true, retries: 2, tolerant: true },
  { id: "constrained", label: "Schema-constrained decoding", validates: true, retries: 0, tolerant: false, constrained: true },
];

export interface PolicyScore {
  /** Probability the caller ends up holding a valid object. */
  valid: number;
  /** Bad output that nothing noticed. */
  silent: number;
  /** Failures that are detected and surfaced as errors. */
  loud: number;
  calls: number;
  tokens: number;
}

export function effectiveRate(policy: Policy, a: Assumptions): number {
  if (policy.constrained) return 1;
  return policy.tolerant ? a.p + (1 - a.p) * a.cosmetic : a.p;
}

export function scorePolicy(policy: Policy, a: Assumptions): PolicyScore {
  const s = effectiveRate(policy, a);
  let calls = 0;
  let tokens = 0;
  for (let i = 0; i <= policy.retries; i++) {
    const reach = (1 - s) ** i; // probability attempt i happens
    calls += reach;
    tokens += reach * (T0 + i * (T1 + TF) + T1);
  }
  if (!policy.validates) return { valid: a.p, silent: 1 - a.p, loud: 0, calls: 1, tokens: T0 + T1 };
  const valid = 1 - (1 - s) ** (policy.retries + 1);
  return { valid, silent: 0, loud: 1 - valid, calls, tokens };
}
