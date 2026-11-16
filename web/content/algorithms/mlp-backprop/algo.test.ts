import { describe, expect, it } from "vitest";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import {
  type Activation,
  DEFAULT_TRAIN,
  PHASES,
  type Net,
  batchLossAndGrads,
  initNet,
  inspectAlgo,
  trailToArray,
  trainAlgo,
} from "./algo";

function withWeight(net: Net, l: number, k: number, delta: number, which: "W" | "b"): Net {
  return {
    ...net,
    layers: net.layers.map((layer, li) =>
      li !== l ? layer : { ...layer, [which]: layer[which].map((v, ki) => (ki === k ? v + delta : v)) },
    ),
  };
}

describe("backprop gradients match finite differences", () => {
  const batch = makeClassification2D("moons", { n: 12, seed: 3 });
  const l2 = 0.01;
  const h = 1e-5;

  for (const activation of ["tanh", "relu", "sigmoid"] as Activation[]) {
    it(`${activation}, 2-3-3-1 net, with L2`, () => {
      // Non-zero biases: with b = 0, a sample whose ReLU inputs are all dead puts the next
      // layer exactly on the kink (z = 0), where finite differences are meaningless.
      const rng = createRng(11);
      const base = initNet([2, 3, 3, 1], activation, rng);
      const net: Net = { ...base, layers: base.layers.map((ly) => ({ ...ly, b: ly.b.map(() => 0.1 + 0.2 * rng.next()) })) };
      const { dW, db } = batchLossAndGrads(net, batch, l2);
      const lossAt = (n: Net) => batchLossAndGrads(n, batch, l2).loss;

      net.layers.forEach((layer, l) => {
        for (const which of ["W", "b"] as const) {
          const analytic = which === "W" ? dW[l] : db[l];
          layer[which].forEach((_, k) => {
            const numeric = (lossAt(withWeight(net, l, k, h, which)) - lossAt(withWeight(net, l, k, -h, which))) / (2 * h);
            expect(analytic[k]).toBeCloseTo(numeric, 6);
          });
        }
      });
    });
  }
});

describe("trainAlgo", () => {
  it("step() does not mutate the previous state", () => {
    const s0 = trainAlgo.init(DEFAULT_TRAIN);
    const before = JSON.stringify({ net: s0.net, order: s0.order, pos: s0.pos });
    trainAlgo.step(s0);
    expect(JSON.stringify({ net: s0.net, order: s0.order, pos: s0.pos })).toBe(before);
  });

  it("is deterministic for the same params", () => {
    const run = () => {
      let s = trainAlgo.init(DEFAULT_TRAIN);
      for (let i = 0; i < 50; i++) s = trainAlgo.step(s);
      return s.net;
    };
    expect(run()).toEqual(run());
  });

  it("learns XOR with one tanh hidden layer", () => {
    let s = trainAlgo.init({ ...DEFAULT_TRAIN, dataset: "xor", width: 6, lr: 0.3, batchSize: 16 });
    for (let i = 0; i < 1500; i++) s = trainAlgo.step(s);
    expect(s.trainAcc).toBeGreaterThan(0.95);
    expect(s.trainLoss).toBeLessThan(trailToArray(s.trail)[0].train);
  });

  it("wraps epochs and reshuffles", () => {
    let s = trainAlgo.init({ ...DEFAULT_TRAIN, n: 32, batchSize: 16 });
    const firstOrder = s.order;
    s = trainAlgo.step(trainAlgo.step(s));
    expect(s.epoch).toBe(1);
    expect(s.pos).toBe(0);
    expect(s.order).not.toEqual(firstOrder);
  });
});

describe("inspectAlgo", () => {
  it("walks forward → loss → backward → update, then moves to the next sample", () => {
    let s = inspectAlgo.init({ seed: 1, lr: 0.5 });
    expect(s.phase).toBe("ready");
    const seen = [];
    for (let i = 0; i < PHASES.length; i++) {
      s = inspectAlgo.step(s);
      seen.push(s.phase);
    }
    expect(seen).toEqual([...PHASES]);
    const sample = s.sampleIndex;
    s = inspectAlgo.step(s);
    expect(s.phase).toBe("forward-hidden");
    expect(s.sampleIndex).toBe((sample + 1) % 4);
    expect(s.updates).toBe(1);
  });

  it("one update lowers the loss on that sample", () => {
    let s = inspectAlgo.init({ seed: 1, lr: 0.5 });
    while (s.phase !== "update") s = inspectAlgo.step(s);
    expect(s.updated!.lossAfter).toBeLessThan(s.calc.loss);
  });
});
