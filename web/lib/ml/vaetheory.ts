/**
 * Exact optimum of a 1-D linear-Gaussian β-VAE, for the VAE loss lab.
 * Data x ~ N(0, 1); encoder q(z|x) = N(a·x, s²); decoder p(x|z) = N(b·z, σ²); prior N(0, 1).
 * Expected loss  E[(x − bz)²]/(2σ²) + β·KL  with  E[(x − bz)²] = (1 − ab)² + b²s²,  KL = ½(a² + s² − 1 − ln s²).
 * Optimising b, then s for a fixed SNR r = a²/s², gives D = 1/(1+r), KL = ½ ln(1+r), and the
 * optimum 1 + r = 1/(βσ²) when that exceeds 1, else r = 0 (posterior collapse).
 */
export interface VaeOptimum {
  /** KL term in nats (the "rate"). */
  rate: number;
  /** Expected squared reconstruction error (the "distortion"); 1 = predicting the mean. */
  distortion: number;
  collapsed: boolean;
  a: number;
  s: number;
  b: number;
}

export function vaeOptimum(beta: number, sigma2: number): VaeOptimum {
  const u = Math.max(1, 1 / (beta * sigma2));
  const r = u - 1;
  const s2 = 1 / u;
  const a = Math.sqrt(r * s2);
  const s = Math.sqrt(s2);
  const b = a / (a * a + s2 || 1);
  return { rate: 0.5 * Math.log(u), distortion: 1 / u, collapsed: r === 0, a, s, b };
}

/** The expected β-VAE loss for arbitrary (a, s, b): used to verify the closed form numerically. */
export function vaeLoss(a: number, s: number, b: number, beta: number, sigma2: number): number {
  const recon = ((1 - a * b) ** 2 + b * b * s * s) / (2 * sigma2);
  const klTerm = 0.5 * (a * a + s * s - 1 - Math.log(s * s));
  return recon + beta * klTerm;
}
