import { createRng } from "@/lib/engine/random";

/** Unlabelled 2-D data for clustering (task "clustering-2d") and PCA ("dim-reduction"). */
export interface Point2 {
  x: number;
  y: number;
  /** Ground-truth group, kept for scoring only; algorithms never see it. */
  truth?: number;
}

export const CLUSTER_DATASETS = {
  blobs3: "3 blobs",
  blobs5: "5 blobs",
  uneven: "Uneven sizes",
  elongated: "Elongated",
  rings: "Rings",
} as const;

export type ClusterDataset = keyof typeof CLUSTER_DATASETS;

export function makeClusters(name: ClusterDataset, { n = 240, seed = 1 }: { n?: number; seed?: number } = {}): Point2[] {
  const rng = createRng(seed);
  const pts: Point2[] = [];
  const blob = (cx: number, cy: number, s: number, count: number, truth: number, sx = s, sy = s) => {
    for (let i = 0; i < count; i++) pts.push({ x: cx + rng.normal() * sx, y: cy + rng.normal() * sy, truth });
  };
  switch (name) {
    case "blobs3":
      blob(-0.6, 0.55, 0.18, n / 3, 0);
      blob(0.65, 0.4, 0.18, n / 3, 1);
      blob(0, -0.6, 0.18, n / 3, 2);
      break;
    case "blobs5":
      [[-0.8, 0.7], [0.1, 0.8], [0.85, 0.2], [-0.5, -0.55], [0.5, -0.75]].forEach(([cx, cy], k) => blob(cx, cy, 0.13, n / 5, k));
      break;
    case "uneven":
      blob(-0.45, 0, 0.42, Math.round(n * 0.75), 0);
      blob(0.85, 0.65, 0.09, Math.round(n * 0.125), 1);
      blob(0.85, -0.65, 0.09, Math.round(n * 0.125), 2);
      break;
    case "elongated":
      blob(0, 0.45, 0.1, n / 2, 0, 0.75, 0.08);
      blob(0, -0.45, 0.1, n / 2, 1, 0.75, 0.08);
      break;
    case "rings":
      for (let i = 0; i < n; i++) {
        const outer = i % 2 === 1;
        const a = rng.next() * 2 * Math.PI;
        const r = (outer ? 0.95 : 0.3) + rng.normal() * 0.05;
        pts.push({ x: r * Math.cos(a), y: r * Math.sin(a), truth: outer ? 1 : 0 });
      }
      break;
  }
  return pts;
}

/** Correlated Gaussian cloud for PCA: main axis at `angle` (radians), std devs `major` ≥ `minor`. */
export function makeCorrelated(
  { n = 160, angle = Math.PI / 6, major = 0.6, minor = 0.15, seed = 1 }: { n?: number; angle?: number; major?: number; minor?: number; seed?: number } = {},
): Point2[] {
  const rng = createRng(seed);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return Array.from({ length: n }, () => {
    const u = rng.normal() * major;
    const v = rng.normal() * minor;
    return { x: c * u - s * v, y: s * u + c * v };
  });
}
