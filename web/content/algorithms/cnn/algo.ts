/** 2-D convolution stepping one output position at a time, plus ReLU and max-pooling. */
import type { StepAlgorithm } from "@/lib/engine/types";

export const N = 12;
export type Image = number[][];

export const IMAGES: Record<string, { name: string; make: () => Image }> = {
  square: { name: "Square", make: () => grid((r, c) => (r >= 3 && r <= 8 && c >= 3 && c <= 8 ? 1 : 0)) },
  seven: { name: "Digit 7", make: () => grid((r, c) => (r === 2 && c >= 3 && c <= 9 ? 1 : c === 10 - Math.floor((r - 2) / 1.5) && r > 2 && r < 11 ? 1 : 0)) },
  cross: { name: "Cross", make: () => grid((r, c) => (r === 5 || r === 6 || c === 5 || c === 6 ? 1 : 0)) },
  diagonal: { name: "Diagonal line", make: () => grid((r, c) => (Math.abs(r - c) <= 0 ? 1 : 0)) },
  gradient: { name: "Gradient", make: () => grid((_, c) => c / (N - 1)) },
};

export const KERNELS: Record<string, { name: string; k: number[][] }> = {
  sobelX: { name: "Sobel x (vertical edges)", k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  sobelY: { name: "Sobel y (horizontal edges)", k: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  blur: { name: "Box blur", k: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
  sharpen: { name: "Sharpen", k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  diag: { name: "Diagonal detector", k: [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]] },
  identity: { name: "Identity", k: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
};

function grid(f: (r: number, c: number) => number): Image {
  return Array.from({ length: N }, (_, r) => Array.from({ length: N }, (_, c) => f(r, c)));
}

export const outSize = (n: number, k: number, stride: number, pad: number) => Math.floor((n + 2 * pad - k) / stride) + 1;

export function convAt(img: Image, k: number[][], i: number, j: number, stride: number, pad: number): { value: number; terms: { x: number; w: number }[] } {
  const terms: { x: number; w: number }[] = [];
  let value = 0;
  for (let u = 0; u < 3; u++)
    for (let v = 0; v < 3; v++) {
      const r = i * stride + u - pad;
      const c = j * stride + v - pad;
      const x = r >= 0 && r < img.length && c >= 0 && c < img[0].length ? img[r][c] : 0;
      value += x * k[u][v];
      terms.push({ x, w: k[u][v] });
    }
  return { value, terms };
}

export function conv2d(img: Image, k: number[][], stride: number, pad: number): number[][] {
  const m = outSize(img.length, 3, stride, pad);
  return Array.from({ length: m }, (_, i) => Array.from({ length: m }, (_, j) => convAt(img, k, i, j, stride, pad).value));
}

export const relu = (m: number[][]) => m.map((r) => r.map((v) => Math.max(0, v)));

export function maxPool(m: number[][], size = 2): number[][] {
  const h = Math.floor(m.length / size);
  return Array.from({ length: h }, (_, i) => Array.from({ length: h }, (_, j) => Math.max(...m.slice(i * size, i * size + size).flatMap((r) => r.slice(j * size, j * size + size)))));
}

export interface Params {
  image: Image;
  kernel: number[][];
  stride: number;
  pad: number;
}

export interface State {
  params: Params;
  /** Number of output cells computed so far (row-major). */
  pos: number;
  total: number;
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const m = outSize(params.image.length, 3, params.stride, params.pad);
    return { params, pos: 0, total: m * m };
  },
  step: (s) => ({ ...s, pos: Math.min(s.total, s.pos + 1) }),
  isDone: (s) => s.pos >= s.total,
};
