import { createRng } from "@/lib/engine/random";

/**
 * Shared 2-D binary classification datasets (task "classification-2d").
 * Every classifier playground uses these so compare mode can show two
 * algorithms on identical data. Points lie roughly in [-1, 1]².
 */
export interface LabeledPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

export const DATASETS_2D = {
  xor: "XOR",
  circles: "Circles",
  moons: "Moons",
  spiral: "Spiral",
  blobs: "Blobs",
} as const;

export type Dataset2D = keyof typeof DATASETS_2D;

export interface Dataset2DOptions {
  n?: number;
  /** Std-dev of Gaussian noise added to each coordinate. */
  noise?: number;
  seed?: number;
}

export function makeClassification2D(
  name: Dataset2D,
  { n = 200, noise = 0.08, seed = 1 }: Dataset2DOptions = {},
): LabeledPoint[] {
  const rng = createRng(seed);
  const pts: LabeledPoint[] = [];
  const jitter = () => rng.normal() * noise;

  for (let i = 0; i < n; i++) {
    const label: 0 | 1 = i % 2 === 0 ? 0 : 1;
    let x = 0;
    let y = 0;
    switch (name) {
      case "xor": {
        x = rng.next() * 1.8 - 0.9;
        y = rng.next() * 1.8 - 0.9;
        // keep a small margin around the axes so the classes are separable
        x += Math.sign(x) * 0.08;
        y += Math.sign(y) * 0.08;
        const l: 0 | 1 = x * y > 0 ? 1 : 0;
        pts.push({ x: x + jitter(), y: y + jitter(), label: l });
        continue;
      }
      case "circles": {
        const r = label === 0 ? 0.35 : 0.85;
        const a = rng.next() * 2 * Math.PI;
        x = r * Math.cos(a);
        y = r * Math.sin(a);
        break;
      }
      case "moons": {
        const a = rng.next() * Math.PI;
        if (label === 0) {
          x = Math.cos(a) - 0.5;
          y = Math.sin(a) - 0.25;
        } else {
          x = 1 - Math.cos(a) - 0.5;
          y = 0.5 - Math.sin(a) - 0.25;
        }
        x *= 0.75;
        y *= 0.75;
        break;
      }
      case "spiral": {
        const t = (Math.floor(i / 2) / (n / 2)) * 1.75 * Math.PI + 0.3;
        const r = (t / (2.2 * Math.PI)) * 0.95;
        const offset = label === 0 ? 0 : Math.PI;
        x = r * Math.cos(t + offset);
        y = r * Math.sin(t + offset);
        break;
      }
      case "blobs": {
        const c = label === 0 ? -0.45 : 0.45;
        x = c + rng.normal() * 0.25;
        y = c + rng.normal() * 0.25;
        break;
      }
    }
    pts.push({ x: x + jitter(), y: y + jitter(), label });
  }
  return pts;
}
