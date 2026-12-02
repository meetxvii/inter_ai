/**
 * PCA in 2-D: closed-form eigen-decomposition of the 2×2 covariance matrix, plus
 * the projected variance and reconstruction error for any direction θ.
 */
export interface XY {
  x: number;
  y: number;
}

export interface Pca {
  mean: XY;
  cov: [[number, number], [number, number]];
  /** Eigenvalues, largest first. */
  values: [number, number];
  /** Unit eigenvectors matching `values`. */
  vectors: [XY, XY];
  total: number;
}

export function fitPca(data: XY[]): Pca {
  const n = data.length;
  const mean = { x: data.reduce((s, p) => s + p.x, 0) / n, y: data.reduce((s, p) => s + p.y, 0) / n };
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (const p of data) {
    const dx = p.x - mean.x;
    const dy = p.y - mean.y;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  const a = sxx / (n - 1);
  const c = syy / (n - 1);
  const b = sxy / (n - 1);
  // Symmetric 2×2 [[a, b], [b, c]]: closed-form eigenvalues.
  const mid = (a + c) / 2;
  const rad = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  const l1 = mid + rad;
  const l2 = mid - rad;
  const angle = 0.5 * Math.atan2(2 * b, a - c);
  const v1 = { x: Math.cos(angle), y: Math.sin(angle) };
  const v2 = { x: -v1.y, y: v1.x };
  return { mean, cov: [[a, b], [b, c]], values: [l1, l2], vectors: [v1, v2], total: a + c };
}

/** Variance of the data projected onto the unit direction at angle θ: vᵀΣv. */
export function projectedVariance(p: Pca, theta: number): number {
  const vx = Math.cos(theta);
  const vy = Math.sin(theta);
  return p.cov[0][0] * vx * vx + 2 * p.cov[0][1] * vx * vy + p.cov[1][1] * vy * vy;
}

/** Mean squared perpendicular distance to the line through the mean at angle θ (n−1 denominator). */
export function reconstructionError(data: XY[], p: Pca, theta: number): number {
  const vx = Math.cos(theta);
  const vy = Math.sin(theta);
  let s = 0;
  for (const q of data) {
    const dx = q.x - p.mean.x;
    const dy = q.y - p.mean.y;
    const t = dx * vx + dy * vy;
    s += (dx - t * vx) ** 2 + (dy - t * vy) ** 2;
  }
  return s / (data.length - 1);
}

/** Angle of PC1 in [0, π). */
export const pc1Angle = (p: Pca) => {
  const a = Math.atan2(p.vectors[0].y, p.vectors[0].x);
  return ((a % Math.PI) + Math.PI) % Math.PI;
};

export function standardise(data: XY[]): XY[] {
  const n = data.length;
  const mx = data.reduce((s, p) => s + p.x, 0) / n;
  const my = data.reduce((s, p) => s + p.y, 0) / n;
  const sx = Math.sqrt(data.reduce((s, p) => s + (p.x - mx) ** 2, 0) / (n - 1)) || 1;
  const sy = Math.sqrt(data.reduce((s, p) => s + (p.y - my) ** 2, 0) / (n - 1)) || 1;
  // Scale to unit variance, then shrink to fit the plot (0.4 instead of 1): only relative scale matters to PCA.
  return data.map((p) => ({ x: ((p.x - mx) / sx) * 0.4, y: ((p.y - my) / sy) * 0.4 }));
}
