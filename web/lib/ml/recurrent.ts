/** Recurrent-network experiments shared by the RNN and LSTM/GRU pages. */
import { createRng } from "@/lib/engine/random";

export const sig = (z: number) => 1 / (1 + Math.exp(-z));

/** Random orthogonal n×n matrix (Gram–Schmidt): all singular values 1, so ρ·Q has spectral radius ρ. */
export function orthogonal(n: number, seed: number): number[][] {
  const rng = createRng(seed);
  const Q: number[][] = [];
  for (let i = 0; i < n; i++) {
    let v = Array.from({ length: n }, () => rng.normal());
    for (const q of Q) {
      const d = v.reduce((s, x, k) => s + x * q[k], 0);
      v = v.map((x, k) => x - d * q[k]);
    }
    const norm = Math.hypot(...v);
    Q.push(v.map((x) => x / norm));
  }
  return Q;
}

export interface RnnRun {
  /** hidden[t][i] */
  hidden: number[][];
  /** ‖h_t(with pulse) − h_t(without)‖: how much of the pulse is still in the state */
  memory: number[];
  /** ‖∂h_T / ∂h_t‖ (Frobenius), back-propagated through time from the last step */
  gradient: number[];
}

/** h_t = tanh(ρ·Q h_{t−1} + u·x_t), with a pulse x = 1 at `pulseAt` and a small background input. */
export function runRnn({ n = 8, T = 40, rho, pulseAt = 3, seed = 1, linear = false }: { n?: number; T?: number; rho: number; pulseAt?: number; seed?: number; linear?: boolean }): RnnRun {
  const Q = orthogonal(n, seed);
  const rng = createRng(seed + 7);
  const u = Array.from({ length: n }, () => rng.normal() * 0.8);
  const bg = Array.from({ length: T }, () => rng.normal() * 0.05);
  const f = linear ? (z: number) => z : Math.tanh;
  const simulate = (pulse: boolean) => {
    const hs: number[][] = [];
    const zs: number[][] = [];
    let h = new Array(n).fill(0);
    for (let t = 0; t < T; t++) {
      const x = bg[t] + (pulse && t === pulseAt ? 1 : 0);
      const z = Q.map((row, i) => rho * row.reduce((s, q, j) => s + q * h[j], 0) + u[i] * x);
      zs.push(z);
      h = z.map(f);
      hs.push(h);
    }
    return { hs, zs };
  };
  const on = simulate(true);
  const off = simulate(false);
  const memory = on.hs.map((h, t) => Math.hypot(...h.map((v, i) => v - off.hs[t][i])));
  // J = ∂h_T/∂h_t, built backwards: J_{t−1} = J_t · diag(f'(z_t)) · ρQ
  let J: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  const gradient = new Array(T).fill(0);
  gradient[T - 1] = Math.sqrt(n);
  for (let t = T - 1; t > 0; t--) {
    const d = on.zs[t].map((z) => (linear ? 1 : 1 - Math.tanh(z) ** 2));
    J = J.map((row) => Q[0].map((_, j) => row.reduce((s, v, k) => s + v * d[k] * rho * Q[k][j], 0)));
    gradient[t - 1] = Math.sqrt(J.flat().reduce((s, v) => s + v * v, 0));
  }
  return { hidden: on.hs, memory, gradient };
}

export interface GateTrace {
  forget: number[];
  input: number[];
  output: number[];
  cell: number[];
  hidden: number[];
}

/**
 * One-unit LSTM wired to store a value: input gate opens only on the write signal at `writeAt`,
 * forget gate = σ(forgetBias) the rest of the time. Returns gate values and the remembered cell.
 */
export function runLstm({ T = 40, writeAt = 3, value = 1, forgetBias }: { T?: number; writeAt?: number; value?: number; forgetBias: number }): GateTrace {
  const out: GateTrace = { forget: [], input: [], output: [], cell: [], hidden: [] };
  let c = 0;
  for (let t = 0; t < T; t++) {
    const write = t === writeAt ? 1 : 0;
    const i = sig(12 * write - 6);
    const f = sig(forgetBias - 12 * write); // also clear the cell when writing
    const g = Math.tanh(2 * value * write);
    const o = sig(3);
    c = f * c + i * g;
    out.forget.push(f);
    out.input.push(i);
    out.output.push(o);
    out.cell.push(c);
    out.hidden.push(o * Math.tanh(c));
  }
  return out;
}

/** One-unit GRU storing a value: update gate z = σ(−bias) except on the write step. */
export function runGru({ T = 40, writeAt = 3, value = 1, keepBias }: { T?: number; writeAt?: number; value?: number; keepBias: number }): { update: number[]; hidden: number[] } {
  const update: number[] = [];
  const hidden: number[] = [];
  let h = 0;
  for (let t = 0; t < T; t++) {
    const write = t === writeAt ? 1 : 0;
    const z = sig(-keepBias + 12 * write); // z ≈ 1 → overwrite with candidate, z ≈ 0 → keep
    const cand = Math.tanh(2 * value * write);
    h = (1 - z) * h + z * cand;
    update.push(z);
    hidden.push(h);
  }
  return { update, hidden };
}

/** Vanilla one-unit RNN carrying the same value: h = tanh(w·h + 2·x). */
export function runScalarRnn({ T = 40, writeAt = 3, value = 1, w }: { T?: number; writeAt?: number; value?: number; w: number }): number[] {
  const hs: number[] = [];
  let h = 0;
  for (let t = 0; t < T; t++) {
    h = Math.tanh(w * h + (t === writeAt ? 2 * value : 0));
    hs.push(h);
  }
  return hs;
}
