import { createRng } from "@/lib/engine/random";

/** Shared 1-D regression datasets (task "regression-1d"). x lies in [-1, 1]. */
export interface Point1D {
  x: number;
  y: number;
}

export const DATASETS_1D = {
  linear: "Linear",
  outliers: "Linear with outliers",
  curve: "Curve",
  sine: "Sine wave",
} as const;

export type Dataset1D = keyof typeof DATASETS_1D;

export function makeRegression1D(
  name: Dataset1D,
  { n = 40, noise = 0.15, seed = 1 }: { n?: number; noise?: number; seed?: number } = {},
): Point1D[] {
  const rng = createRng(seed);
  const pts: Point1D[] = [];
  for (let i = 0; i < n; i++) {
    const x = -1 + (2 * (i + rng.next())) / n;
    let y: number;
    switch (name) {
      case "linear":
      case "outliers":
        y = 0.8 * x + 0.2;
        break;
      case "curve":
        y = 1.1 * x * x - 0.45;
        break;
      case "sine":
        y = 0.8 * Math.sin(3 * x);
        break;
    }
    pts.push({ x, y: y + rng.normal() * noise });
  }
  if (name === "outliers") {
    for (const i of [Math.floor(n * 0.8), Math.floor(n * 0.86), Math.floor(n * 0.93)]) pts[i] = { ...pts[i], y: pts[i].y - 1.4 };
  }
  return pts;
}
