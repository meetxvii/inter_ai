import { describe, expect, it } from "vitest";
import { createRng } from "@/lib/engine/random";
import { adamInit, adamStep, backward, forward, makeNet, output, zeroGrads, type Act, type Net } from "./net";

const loss = (net: Net, x: number[], y: number[], masks?: (number[] | null)[]) => {
  const o = output(forward(net, x, masks));
  return o.reduce((s, v, i) => s + 0.5 * (v - y[i]) ** 2, 0);
};

describe("dense net", () => {
  for (const act of ["tanh", "sigmoid", "leaky"] as Act[]) {
    it(`backprop matches finite differences (${act}, with dropout mask)`, () => {
      const net = makeNet([3, 4, 2], [act, "linear"], createRng(2));
      const x = [0.3, -0.7, 0.5];
      const y = [0.2, -0.4];
      const masks = [[2, 0, 2, 2], null];
      const c = forward(net, x, masks);
      const g = zeroGrads(net);
      const dIn = backward(net, c, output(c).map((v, i) => v - y[i]), g);
      const h = 1e-6;
      net.forEach((L, l) =>
        L.W.forEach((_, k) => {
          const up = net.map((M, m) => (m === l ? { ...M, W: M.W.map((w, q) => (q === k ? w + h : w)) } : M));
          const dn = net.map((M, m) => (m === l ? { ...M, W: M.W.map((w, q) => (q === k ? w - h : w)) } : M));
          expect(g.W[l][k]).toBeCloseTo((loss(up, x, y, masks) - loss(dn, x, y, masks)) / (2 * h), 5);
        }),
      );
      x.forEach((_, i) => {
        const xu = x.map((v, q) => (q === i ? v + h : v));
        const xd = x.map((v, q) => (q === i ? v - h : v));
        expect(dIn[i]).toBeCloseTo((loss(net, xu, y, masks) - loss(net, xd, y, masks)) / (2 * h), 5);
      });
    });
  }

  it("Adam fits a small regression", () => {
    let net = makeNet([1, 16, 1], ["tanh", "linear"], createRng(1));
    let adam = adamInit(net);
    const xs = Array.from({ length: 30 }, (_, i) => -1 + i / 15);
    for (let it = 0; it < 600; it++) {
      const g = zeroGrads(net);
      for (const x of xs) {
        const c = forward(net, [x]);
        backward(net, c, [output(c)[0] - Math.sin(3 * x)], g);
      }
      ({ net, adam } = adamStep(net, g, adam, 0.02, xs.length));
    }
    const mse = xs.reduce((s, x) => s + (output(forward(net, [x]))[0] - Math.sin(3 * x)) ** 2, 0) / xs.length;
    expect(mse).toBeLessThan(0.01);
  });
});
