import { describe, expect, it } from "vitest";
import { IMAGES, KERNELS, conv2d, maxPool, outSize } from "./algo";

describe("convolution", () => {
  it("output size follows ⌊(n + 2p − k)/s⌋ + 1", () => {
    expect(outSize(12, 3, 1, 0)).toBe(10);
    expect(outSize(12, 3, 1, 1)).toBe(12);
    expect(outSize(12, 3, 2, 1)).toBe(6);
    expect(conv2d(IMAGES.square.make(), KERNELS.identity.k, 2, 0)).toHaveLength(5);
  });

  it("the identity kernel with same padding reproduces the image", () => {
    const img = IMAGES.seven.make();
    expect(conv2d(img, KERNELS.identity.k, 1, 1)).toEqual(img);
  });

  it("Sobel x responds to vertical edges and ignores horizontal ones", () => {
    const out = conv2d(IMAGES.square.make(), KERNELS.sobelX.k, 1, 1);
    expect(out[5][2]).toBe(4); // left edge of the square, rising brightness
    expect(out[5][9]).toBe(-4); // right edge
    expect(out[2][5]).toBe(0); // above the top edge: horizontal, no response
  });

  it("max pooling keeps the largest value in each 2×2 block", () => {
    expect(maxPool([[1, 3, 0, 0], [2, 0, 0, 5], [0, 0, 1, 1], [7, 0, 1, 1]])).toEqual([[3, 5], [7, 1]]);
  });
});
