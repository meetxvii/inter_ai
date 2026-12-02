/** Losses as functions of the residual (regression) or margin (classification), with gradients. */
export const REGRESSION = { mse: "MSE (squared)", mae: "MAE (absolute)", huber: "Huber (δ = 1)", logcosh: "Log-cosh" } as const;
export const CLASSIFICATION = { zeroone: "0-1", hinge: "Hinge", logistic: "Logistic (cross-entropy)", exponential: "Exponential", focal: "Focal (γ = 2)" } as const;
export type RegLoss = keyof typeof REGRESSION;
export type ClsLoss = keyof typeof CLASSIFICATION;

const sig = (z: number) => 1 / (1 + Math.exp(-z));

export function regLoss(l: RegLoss, r: number): number {
  switch (l) {
    case "mse": return r * r;
    case "mae": return Math.abs(r);
    case "huber": return Math.abs(r) <= 1 ? 0.5 * r * r : Math.abs(r) - 0.5;
    case "logcosh": return Math.log(Math.cosh(r));
  }
}

export function regGrad(l: RegLoss, r: number): number {
  switch (l) {
    case "mse": return 2 * r;
    case "mae": return Math.sign(r);
    case "huber": return Math.abs(r) <= 1 ? r : Math.sign(r);
    case "logcosh": return Math.tanh(r);
  }
}

/** Loss in nats as a function of the margin m = y·f(x), y ∈ {−1, +1}. */
export function clsLoss(l: ClsLoss, m: number): number {
  switch (l) {
    case "zeroone": return m <= 0 ? 1 : 0;
    case "hinge": return Math.max(0, 1 - m);
    case "logistic": return Math.log1p(Math.exp(-m));
    case "exponential": return Math.exp(-m);
    case "focal": {
      const p = sig(m);
      return -((1 - p) ** 2) * Math.log(p);
    }
  }
}

export function clsGrad(l: ClsLoss, m: number): number {
  switch (l) {
    case "zeroone": return 0;
    case "hinge": return m < 1 ? -1 : 0;
    case "logistic": return -sig(-m);
    case "exponential": return -Math.exp(-m);
    case "focal": {
      const p = sig(m);
      const dp = p * (1 - p);
      return (2 * (1 - p) * Math.log(p) - ((1 - p) ** 2) / p) * dp;
    }
  }
}

/** Constant prediction minimising the total loss (ternary search on a convex objective). */
export function bestConstant(l: RegLoss, data: number[]): number {
  const total = (c: number) => data.reduce((s, y) => s + regLoss(l, c - y), 0);
  let lo = Math.min(...data) - 1;
  let hi = Math.max(...data) + 1;
  for (let i = 0; i < 200; i++) {
    const a = lo + (hi - lo) / 3;
    const b = hi - (hi - lo) / 3;
    if (total(a) <= total(b)) hi = b;
    else lo = a;
  }
  return (lo + hi) / 2;
}
