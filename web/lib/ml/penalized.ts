/**
 * Penalised least squares by proximal gradient (ISTA): MSE + l2‖w‖² + l1‖w‖₁, bias unpenalised.
 * The soft-threshold step gives exact zeros for L1, unlike a subgradient method.
 */
export function fitPenalized(X: number[][], y: number[], l1: number, l2: number, iters = 3000): number[] {
  const n = X.length;
  const d = X[0].length; // last column = bias
  // Lipschitz constant of ∇MSE = 2 λmax(XᵀX / n), by power iteration
  let v = new Array(d).fill(1);
  let lmax = 1;
  for (let k = 0; k < 60; k++) {
    const Xv = X.map((r) => r.reduce((s, x, j) => s + x * v[j], 0));
    const w = new Array(d).fill(0);
    X.forEach((r, i) => r.forEach((x, j) => (w[j] += (x * Xv[i]) / n)));
    lmax = Math.hypot(...w);
    v = w.map((x) => x / (lmax || 1));
  }
  const L = 2 * lmax + 2 * l2;
  const eta = 1 / L;
  let w = new Array(d).fill(0);
  for (let t = 0; t < iters; t++) {
    const g = new Array(d).fill(0);
    for (let i = 0; i < n; i++) {
      const e = X[i].reduce((s, x, j) => s + x * w[j], 0) - y[i];
      for (let j = 0; j < d; j++) g[j] += (2 * e * X[i][j]) / n;
    }
    for (let j = 0; j < d - 1; j++) g[j] += 2 * l2 * w[j];
    w = w.map((wj, j) => {
      const z = wj - eta * g[j];
      if (j === d - 1) return z;
      const thr = eta * l1;
      return Math.sign(z) * Math.max(0, Math.abs(z) - thr);
    });
  }
  return w;
}
