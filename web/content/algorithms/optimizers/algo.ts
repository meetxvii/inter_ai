/** Five optimizers stepping in lock-step on a 2-D test surface. One step = one update each. */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";

export const SURFACES = {
  ravine: { name: "Ravine (ill-conditioned)", extent: [-3, 3, -1.6, 1.6] as [number, number, number, number], start: [-2.8, 1.2], f: (x: number, y: number) => 0.05 * x * x + 2 * y * y, g: (x: number, y: number) => [0.1 * x, 4 * y] },
  rosenbrock: { name: "Rosenbrock valley", extent: [-2, 2, -1, 3] as [number, number, number, number], start: [-1.5, 2.5], f: (x: number, y: number) => (1 - x) ** 2 + 10 * (y - x * x) ** 2, g: (x: number, y: number) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)] },
  saddle: { name: "Saddle", extent: [-3, 3, -2.5, 2.5] as [number, number, number, number], start: [2.5, 0.02], f: (x: number, y: number) => 0.5 * x * x + 0.25 * y ** 4 - y * y, g: (x: number, y: number) => [x, y ** 3 - 2 * y] },
  bowl: { name: "Round bowl", extent: [-3, 3, -3, 3] as [number, number, number, number], start: [-2.5, 2], f: (x: number, y: number) => 0.5 * (x * x + y * y), g: (x: number, y: number) => [x, y] },
} as const;
export type Surface = keyof typeof SURFACES;

export const OPTIMIZERS = { sgd: "SGD", momentum: "Momentum", nesterov: "Nesterov", rmsprop: "RMSProp", adam: "Adam" } as const;
export type Opt = keyof typeof OPTIMIZERS;
export const OPT_KEYS = Object.keys(OPTIMIZERS) as Opt[];

export interface Params {
  surface: Surface;
  lr: number;
  noise: number;
  seed: number;
}

interface Runner {
  p: [number, number];
  m: [number, number];
  v: [number, number];
  diverged: boolean;
  trail: Trail<{ x: number; y: number; loss: number }>;
}

export interface State {
  params: Params;
  step: number;
  runners: Record<Opt, Runner>;
  rngState: number;
}

export const MAX_STEPS = 300;
export const DEFAULTS: Params = { surface: "ravine", lr: 0.1, noise: 0, seed: 1 };

/** One update of optimizer `o` given gradient g; pure. */
export function update(o: Opt, r: Runner, g: [number, number], lr: number, t: number, grad: (x: number, y: number) => number[]): Pick<Runner, "p" | "m" | "v"> {
  const [x, y] = r.p;
  switch (o) {
    case "sgd":
      return { p: [x - lr * g[0], y - lr * g[1]], m: r.m, v: r.v };
    case "momentum": {
      const m: [number, number] = [0.9 * r.m[0] + g[0], 0.9 * r.m[1] + g[1]];
      return { p: [x - lr * m[0], y - lr * m[1]], m, v: r.v };
    }
    case "nesterov": {
      // gradient at the look-ahead point θ − η·β·m
      const la = grad(x - lr * 0.9 * r.m[0], y - lr * 0.9 * r.m[1]);
      const noise = [g[0] - grad(x, y)[0], g[1] - grad(x, y)[1]];
      const m: [number, number] = [0.9 * r.m[0] + la[0] + noise[0], 0.9 * r.m[1] + la[1] + noise[1]];
      return { p: [x - lr * m[0], y - lr * m[1]], m, v: r.v };
    }
    case "rmsprop": {
      const v: [number, number] = [0.9 * r.v[0] + 0.1 * g[0] ** 2, 0.9 * r.v[1] + 0.1 * g[1] ** 2];
      return { p: [x - (lr * g[0]) / (Math.sqrt(v[0]) + 1e-8), y - (lr * g[1]) / (Math.sqrt(v[1]) + 1e-8)], m: r.m, v };
    }
    case "adam": {
      const m: [number, number] = [0.9 * r.m[0] + 0.1 * g[0], 0.9 * r.m[1] + 0.1 * g[1]];
      const v: [number, number] = [0.999 * r.v[0] + 0.001 * g[0] ** 2, 0.999 * r.v[1] + 0.001 * g[1] ** 2];
      const c1 = 1 - 0.9 ** t;
      const c2 = 1 - 0.999 ** t;
      return { p: [x - (lr * m[0]) / c1 / (Math.sqrt(v[0] / c2) + 1e-8), y - (lr * m[1]) / c1 / (Math.sqrt(v[1] / c2) + 1e-8)], m, v };
    }
  }
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const S = SURFACES[params.surface];
    const [x, y] = S.start;
    const runners = Object.fromEntries(
      OPT_KEYS.map((o) => [o, { p: [x, y], m: [0, 0], v: [0, 0], diverged: false, trail: pushTrail(null, { x, y, loss: S.f(x, y) }) }]),
    ) as Record<Opt, Runner>;
    return { params, step: 0, runners, rngState: createRng(params.seed).state };
  },
  step(s) {
    const S = SURFACES[s.params.surface];
    const rng = createRng(s.rngState);
    const t = s.step + 1;
    const runners = {} as Record<Opt, Runner>;
    const noise: [number, number] = [rng.normal() * s.params.noise, rng.normal() * s.params.noise]; // same noise for all: fair race
    for (const o of OPT_KEYS) {
      const r = s.runners[o];
      if (r.diverged) {
        runners[o] = r;
        continue;
      }
      const g0 = S.g(r.p[0], r.p[1]);
      const g: [number, number] = [g0[0] + noise[0], g0[1] + noise[1]];
      const next = update(o, r, g, s.params.lr, t, S.g);
      const loss = S.f(next.p[0], next.p[1]);
      const diverged = !Number.isFinite(loss) || Math.hypot(...next.p) > 1e3;
      runners[o] = { ...next, diverged, trail: diverged ? r.trail : pushTrail(r.trail, { x: next.p[0], y: next.p[1], loss }) };
    }
    return { ...s, step: t, runners, rngState: rng.state };
  },
  isDone: (s) => s.step >= MAX_STEPS,
};
