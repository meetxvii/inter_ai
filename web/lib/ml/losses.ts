/**
 * Shared loss functions, metrics and a tiny loss-agnostic fitter, used by the
 * "Loss functions & metrics" labs (losslab.tsx) across modules.
 *
 * Conventions
 * - Regression losses take the residual e = y − ŷ and return (loss, dLoss/dŷ).
 * - Margin losses take m = y·f(x) with y ∈ {−1, +1}; gradients are dLoss/dm.
 * - Binary metrics take labels in {0, 1} and scores/probabilities in [0, 1].
 */

export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
/** log(1 + e^z) without overflow. */
export const softplus = (z: number) => (z > 30 ? z : z < -30 ? Math.exp(z) : Math.log1p(Math.exp(z)));

// ---------- regression losses ----------

export type RegLossId = "mse" | "mae" | "huber" | "logcosh" | "quantile" | "epsilon";

export const REG_LOSS_NAMES: Record<RegLossId, string> = {
  mse: "MSE",
  mae: "MAE",
  huber: "Huber",
  logcosh: "Log-cosh",
  quantile: "Quantile (pinball)",
  epsilon: "ε-insensitive",
};

export interface RegLossOpts {
  /** Huber threshold. */
  delta?: number;
  /** Quantile level τ ∈ (0, 1). */
  tau?: number;
  /** ε-insensitive tube half-width. */
  eps?: number;
}

/** Loss of residual e = y − ŷ. */
export function regLoss(id: RegLossId, e: number, o: RegLossOpts = {}): number {
  const a = Math.abs(e);
  switch (id) {
    case "mse":
      return e * e;
    case "mae":
      return a;
    case "huber": {
      const d = o.delta ?? 1;
      return a <= d ? 0.5 * e * e : d * (a - 0.5 * d);
    }
    case "logcosh":
      // log(cosh e) = |e| + log(1 + e^{-2|e|}) − log 2, stable for large |e|
      return a + Math.log1p(Math.exp(-2 * a)) - Math.LN2;
    case "quantile": {
      const t = o.tau ?? 0.5;
      return e >= 0 ? t * e : (t - 1) * e;
    }
    case "epsilon":
      return Math.max(0, a - (o.eps ?? 0.1));
  }
}

/** dLoss/dŷ (note the sign: e = y − ŷ, so dLoss/dŷ = −dLoss/de). */
export function regLossGrad(id: RegLossId, e: number, o: RegLossOpts = {}): number {
  let dde: number;
  switch (id) {
    case "mse":
      dde = 2 * e;
      break;
    case "mae":
      dde = Math.sign(e);
      break;
    case "huber": {
      const d = o.delta ?? 1;
      dde = Math.abs(e) <= d ? e : d * Math.sign(e);
      break;
    }
    case "logcosh":
      dde = Math.tanh(e);
      break;
    case "quantile": {
      const t = o.tau ?? 0.5;
      dde = e >= 0 ? t : t - 1;
      break;
    }
    case "epsilon":
      dde = Math.abs(e) > (o.eps ?? 0.1) ? Math.sign(e) : 0;
      break;
  }
  return -dde;
}

// ---------- margin (binary classification) losses ----------

export type MarginLossId =
  | "logistic"
  | "hinge"
  | "sqhinge"
  | "perceptron"
  | "exponential"
  | "modhuber"
  | "squared"
  | "brier"
  | "focal"
  | "zeroone";

export const MARGIN_LOSS_NAMES: Record<MarginLossId, string> = {
  logistic: "Log loss",
  hinge: "Hinge",
  sqhinge: "Squared hinge",
  perceptron: "Perceptron",
  exponential: "Exponential",
  modhuber: "Modified Huber",
  squared: "Squared error",
  brier: "Brier (MSE on p)",
  focal: "Focal (γ = 2)",
  zeroone: "0-1",
};

/** Loss of margin m = y·f(x). Log loss is in nats. */
export function marginLoss(id: MarginLossId, m: number, gamma = 2): number {
  switch (id) {
    case "logistic":
      return softplus(-m);
    case "hinge":
      return Math.max(0, 1 - m);
    case "sqhinge":
      return Math.max(0, 1 - m) ** 2;
    case "perceptron":
      return Math.max(0, -m);
    case "exponential":
      return Math.exp(-m);
    case "modhuber":
      return m >= -1 ? Math.max(0, 1 - m) ** 2 : -4 * m;
    case "squared":
      return (1 - m) ** 2;
    case "brier":
      return (1 - sigmoid(m)) ** 2;
    case "focal": {
      const p = sigmoid(m);
      return (1 - p) ** gamma * softplus(-m);
    }
    case "zeroone":
      return m <= 0 ? 1 : 0;
  }
}

/** dLoss/dm. */
export function marginLossGrad(id: MarginLossId, m: number, gamma = 2): number {
  switch (id) {
    case "logistic":
      return -sigmoid(-m);
    case "hinge":
      return m < 1 ? -1 : 0;
    case "sqhinge":
      return m < 1 ? -2 * (1 - m) : 0;
    case "perceptron":
      // the perceptron updates on m ≤ 0 (otherwise w = 0 would be a fixed point)
      return m <= 0 ? -1 : 0;
    case "exponential":
      return -Math.exp(-m);
    case "modhuber":
      return m >= -1 ? (m < 1 ? -2 * (1 - m) : 0) : -4;
    case "squared":
      return -2 * (1 - m);
    case "brier": {
      const p = sigmoid(m);
      return -2 * (1 - p) * p * (1 - p);
    }
    case "focal": {
      // L = (1-p)^γ · (−log p), p = σ(m), dp/dm = p(1−p)
      const p = sigmoid(m);
      const q = 1 - p;
      const dLdp = -gamma * q ** (gamma - 1) * softplus(-m) - q ** gamma / p;
      return dLdp * p * q;
    }
    case "zeroone":
      return 0;
  }
}

// ---------- fitting ----------

export interface FitOptions {
  epochs?: number;
  lr?: number;
  /** L2 penalty on weights (not the bias, assumed to be the last feature). */
  l2?: number;
  /** L1 penalty on weights (subgradient; not the bias). */
  l1?: number;
  /** Initial weights (defaults to zeros). */
  init?: number[];
  /** Per-sample weights. */
  sampleWeight?: number[];
  /** Set when the last column is NOT a bias, so it is penalised too. */
  noBias?: boolean;
}

/**
 * Full-batch Adam on a model that is linear in its parameters: ŷ = w·x.
 * `dLoss(pred, i)` returns dLoss_i/dŷ_i. The bias, if any, is the last column of X.
 * Deterministic; used by regression and classification labs alike.
 */
export function fitLinear(
  X: number[][],
  dLoss: (pred: number, i: number) => number,
  { epochs = 400, lr = 0.05, l2 = 0, l1 = 0, init, sampleWeight, noBias = false }: FitOptions = {},
): number[] {
  const d = X[0]?.length ?? 0;
  const w = init ? [...init] : new Array(d).fill(0);
  const m = new Array(d).fill(0);
  const v = new Array(d).fill(0);
  const n = X.length;
  const sw = sampleWeight ?? new Array(n).fill(1);
  const swSum = sw.reduce((a, b) => a + b, 0) || 1;
  const b1 = 0.9;
  const b2 = 0.999;
  for (let t = 1; t <= epochs; t++) {
    const g = new Array(d).fill(0);
    for (let i = 0; i < n; i++) {
      const xi = X[i];
      let p = 0;
      for (let j = 0; j < d; j++) p += w[j] * xi[j];
      const gi = (dLoss(p, i) * sw[i]) / swSum;
      for (let j = 0; j < d; j++) g[j] += gi * xi[j];
    }
    const penalised = noBias ? d : d - 1;
    for (let j = 0; j < penalised; j++) g[j] += 2 * l2 * w[j] + l1 * Math.sign(w[j]);
    // linear decay to 2% so subgradient losses (MAE, hinge, quantile) settle instead of jittering
    const decay = 1 - 0.98 * ((t - 1) / epochs);
    const lrT = (decay * lr * Math.sqrt(1 - b2 ** t)) / (1 - b1 ** t);
    for (let j = 0; j < d; j++) {
      m[j] = b1 * m[j] + (1 - b1) * g[j];
      v[j] = b2 * v[j] + (1 - b2) * g[j] * g[j];
      w[j] -= (lrT * m[j]) / (Math.sqrt(v[j]) + 1e-8);
    }
  }
  return w;
}

export const dot = (w: number[], x: number[]) => w.reduce((s, wi, i) => s + wi * x[i], 0);

// ---------- regression metrics ----------

export interface RegMetrics {
  mse: number;
  rmse: number;
  mae: number;
  r2: number;
  maxError: number;
  medae: number;
}

export function regressionMetrics(y: number[], yhat: number[]): RegMetrics {
  const n = y.length;
  const mean = y.reduce((a, b) => a + b, 0) / n;
  let sse = 0;
  let sae = 0;
  let sst = 0;
  let maxError = 0;
  const abs: number[] = [];
  for (let i = 0; i < n; i++) {
    const e = y[i] - yhat[i];
    sse += e * e;
    sae += Math.abs(e);
    sst += (y[i] - mean) ** 2;
    maxError = Math.max(maxError, Math.abs(e));
    abs.push(Math.abs(e));
  }
  return { mse: sse / n, rmse: Math.sqrt(sse / n), mae: sae / n, r2: sst > 0 ? 1 - sse / sst : 0, maxError, medae: median(abs) };
}

export function median(xs: number[]): number {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const k = s.length >> 1;
  return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
}

export function quantile(xs: number[], q: number): number {
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

// ---------- binary classification metrics ----------

export interface Confusion {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export function confusion(y: number[], p: number[], threshold = 0.5): Confusion {
  const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
  for (let i = 0; i < y.length; i++) {
    const pred = p[i] >= threshold ? 1 : 0;
    if (pred === 1 && y[i] === 1) c.tp++;
    else if (pred === 1) c.fp++;
    else if (y[i] === 1) c.fn++;
    else c.tn++;
  }
  return c;
}

const safeDiv = (a: number, b: number) => (b === 0 ? 0 : a / b);

export interface BinaryMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  balancedAccuracy: number;
  mcc: number;
}

export function binaryMetrics(c: Confusion): BinaryMetrics {
  const n = c.tp + c.fp + c.tn + c.fn;
  const precision = safeDiv(c.tp, c.tp + c.fp);
  const recall = safeDiv(c.tp, c.tp + c.fn);
  const specificity = safeDiv(c.tn, c.tn + c.fp);
  const denom = Math.sqrt((c.tp + c.fp) * (c.tp + c.fn) * (c.tn + c.fp) * (c.tn + c.fn));
  return {
    accuracy: safeDiv(c.tp + c.tn, n),
    precision,
    recall,
    specificity,
    f1: safeDiv(2 * precision * recall, precision + recall),
    balancedAccuracy: (recall + specificity) / 2,
    mcc: denom === 0 ? 0 : (c.tp * c.tn - c.fp * c.fn) / denom,
  };
}

const EPS = 1e-7;
const clip = (p: number) => Math.min(1 - EPS, Math.max(EPS, p));

/** Mean binary cross-entropy in nats. */
export function logLoss(y: number[], p: number[]): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s -= y[i] === 1 ? Math.log(clip(p[i])) : Math.log(1 - clip(p[i]));
  return s / y.length;
}

export function brier(y: number[], p: number[]): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += (p[i] - y[i]) ** 2;
  return s / y.length;
}

/** ROC AUC = P(score of a random positive > score of a random negative), ties count ½. */
export function auc(y: number[], s: number[]): number {
  const idx = y.map((_, i) => i).sort((a, b) => s[a] - s[b]);
  // average ranks for ties
  const rank = new Array(y.length).fill(0);
  for (let i = 0; i < idx.length; ) {
    let j = i;
    while (j + 1 < idx.length && s[idx[j + 1]] === s[idx[i]]) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) rank[idx[k]] = r;
    i = j + 1;
  }
  const nPos = y.filter((v) => v === 1).length;
  const nNeg = y.length - nPos;
  if (nPos === 0 || nNeg === 0) return 0.5;
  const sumPos = rank.reduce((acc, r, i) => acc + (y[i] === 1 ? r : 0), 0);
  return (sumPos - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

/** ROC curve points (fpr, tpr) from the highest threshold down, including (0,0) and (1,1). */
export function rocCurve(y: number[], s: number[]): { x: number; y: number }[] {
  const thresholds = [...new Set(s)].sort((a, b) => b - a);
  const pts = [{ x: 0, y: 0 }];
  for (const t of thresholds) {
    const c = confusion(y, s, t);
    pts.push({ x: safeDiv(c.fp, c.fp + c.tn), y: safeDiv(c.tp, c.tp + c.fn) });
  }
  pts.push({ x: 1, y: 1 });
  return pts;
}

/** Precision-recall curve points (recall, precision). */
export function prCurve(y: number[], s: number[]): { x: number; y: number }[] {
  const thresholds = [...new Set(s)].sort((a, b) => b - a);
  const pts: { x: number; y: number }[] = [];
  for (const t of thresholds) {
    const c = confusion(y, s, t);
    pts.push({ x: safeDiv(c.tp, c.tp + c.fn), y: safeDiv(c.tp, c.tp + c.fp) || 1 });
  }
  return pts;
}

/** Average precision (area under the step PR curve). */
export function averagePrecision(y: number[], s: number[]): number {
  const order = y.map((_, i) => i).sort((a, b) => s[b] - s[a]);
  const nPos = y.filter((v) => v === 1).length;
  if (nPos === 0) return 0;
  let tp = 0;
  let ap = 0;
  order.forEach((i, k) => {
    if (y[i] === 1) {
      tp++;
      ap += tp / (k + 1);
    }
  });
  return ap / nPos;
}

export interface CalibrationBin {
  /** mean predicted probability */
  conf: number;
  /** observed fraction of positives */
  freq: number;
  count: number;
}

export function calibrationBins(y: number[], p: number[], bins = 10): CalibrationBin[] {
  const acc = Array.from({ length: bins }, () => ({ sp: 0, sy: 0, n: 0 }));
  for (let i = 0; i < y.length; i++) {
    const b = Math.min(bins - 1, Math.floor(p[i] * bins));
    acc[b].sp += p[i];
    acc[b].sy += y[i];
    acc[b].n++;
  }
  return acc.filter((a) => a.n > 0).map((a) => ({ conf: a.sp / a.n, freq: a.sy / a.n, count: a.n }));
}

/** Expected calibration error: count-weighted |confidence − frequency| over bins. */
export function ece(y: number[], p: number[], bins = 10): number {
  const b = calibrationBins(y, p, bins);
  const n = y.length;
  return b.reduce((s, x) => s + (x.count / n) * Math.abs(x.conf - x.freq), 0);
}

// ---------- multiclass ----------

export function softmax(z: number[], temperature = 1): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp((v - m) / temperature));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Cross-entropy (nats) of probabilities p against target class t, with optional label smoothing ε. */
export function crossEntropy(p: number[], t: number, smoothing = 0): number {
  const K = p.length;
  let s = 0;
  for (let k = 0; k < K; k++) {
    const q = (k === t ? 1 - smoothing : 0) + smoothing / K;
    if (q > 0) s -= q * Math.log(clip(p[k]));
  }
  return s;
}

/** Multiclass focal loss −(1 − p_t)^γ log p_t. */
export const focalMulti = (p: number[], t: number, gamma = 2) => -((1 - p[t]) ** gamma) * Math.log(clip(p[t]));

/** Multiclass hinge (Crammer–Singer): max(0, 1 + max_{k≠t} z_k − z_t). */
export function multiHinge(z: number[], t: number): number {
  let best = -Infinity;
  z.forEach((v, k) => {
    if (k !== t) best = Math.max(best, v);
  });
  return Math.max(0, 1 + best - z[t]);
}

/** Squared error between probabilities and the one-hot target (multiclass Brier). */
export const multiBrier = (p: number[], t: number) => p.reduce((s, v, k) => s + (v - (k === t ? 1 : 0)) ** 2, 0);

/** Is the target among the k highest-probability classes? */
export function inTopK(p: number[], t: number, k: number): boolean {
  const above = p.filter((v, i) => i !== t && v > p[t]).length;
  return above < k;
}

/** KL(p ‖ q) in nats. */
export function kl(p: number[], q: number[]): number {
  return p.reduce((s, v, i) => (v > 0 ? s + v * Math.log(v / clip(q[i])) : s), 0);
}

export function entropy(p: number[]): number {
  return p.reduce((s, v) => (v > 0 ? s - v * Math.log(v) : s), 0);
}

// ---------- clustering metrics ----------

export interface Pt {
  x: number;
  y: number;
}

const d2 = (a: Pt, b: Pt) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

export function centroidsOf(points: Pt[], labels: number[], k: number): Pt[] {
  const acc = Array.from({ length: k }, () => ({ x: 0, y: 0, n: 0 }));
  points.forEach((p, i) => {
    acc[labels[i]].x += p.x;
    acc[labels[i]].y += p.y;
    acc[labels[i]].n++;
  });
  return acc.map((a) => (a.n ? { x: a.x / a.n, y: a.y / a.n } : { x: 0, y: 0 }));
}

/** Within-cluster sum of squared distances to the centroid (k-means objective). */
export function inertia(points: Pt[], labels: number[], centers: Pt[]): number {
  return points.reduce((s, p, i) => s + d2(p, centers[labels[i]]), 0);
}

/** Mean silhouette coefficient in [−1, 1]; O(n²). */
export function silhouette(points: Pt[], labels: number[], k: number): number {
  const n = points.length;
  if (k < 2) return 0;
  let total = 0;
  for (let i = 0; i < n; i++) {
    const sums = new Array(k).fill(0);
    const counts = new Array(k).fill(0);
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      sums[labels[j]] += Math.sqrt(d2(points[i], points[j]));
      counts[labels[j]]++;
    }
    const own = labels[i];
    if (counts[own] === 0) continue; // singleton: s = 0
    const a = sums[own] / counts[own];
    let b = Infinity;
    for (let c = 0; c < k; c++) if (c !== own && counts[c] > 0) b = Math.min(b, sums[c] / counts[c]);
    if (!Number.isFinite(b)) continue;
    total += (b - a) / Math.max(a, b);
  }
  return total / n;
}

/** Davies–Bouldin index (lower is better). */
export function daviesBouldin(points: Pt[], labels: number[], centers: Pt[]): number {
  const k = centers.length;
  const scatter = new Array(k).fill(0);
  const counts = new Array(k).fill(0);
  points.forEach((p, i) => {
    scatter[labels[i]] += Math.sqrt(d2(p, centers[labels[i]]));
    counts[labels[i]]++;
  });
  const s = scatter.map((v, c) => (counts[c] ? v / counts[c] : 0));
  let total = 0;
  let used = 0;
  for (let i = 0; i < k; i++) {
    if (!counts[i]) continue;
    let worst = 0;
    for (let j = 0; j < k; j++) {
      if (i === j || !counts[j]) continue;
      worst = Math.max(worst, (s[i] + s[j]) / Math.max(1e-12, Math.sqrt(d2(centers[i], centers[j]))));
    }
    total += worst;
    used++;
  }
  return used ? total / used : 0;
}

/** Calinski–Harabasz index (higher is better). */
export function calinskiHarabasz(points: Pt[], labels: number[], centers: Pt[]): number {
  const n = points.length;
  const k = centers.length;
  if (k < 2 || n <= k) return 0;
  const mean = { x: points.reduce((s, p) => s + p.x, 0) / n, y: points.reduce((s, p) => s + p.y, 0) / n };
  const counts = new Array(k).fill(0);
  labels.forEach((l) => counts[l]++);
  const between = centers.reduce((s, c, i) => s + counts[i] * d2(c, mean), 0);
  const within = inertia(points, labels, centers);
  return within === 0 ? 0 : (between / (k - 1)) / (within / (n - k));
}
