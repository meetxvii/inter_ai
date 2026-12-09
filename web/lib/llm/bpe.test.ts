import { describe, expect, it } from "vitest";
import { END, bestPair, compression, encode, initBpe, isBpeDone, stepBpe } from "./bpe";

const CORPUS = "low low low low low lower lower newest newest newest newest newest newest widest widest widest";

function train(corpus: string, merges: number) {
  let s = initBpe(corpus);
  for (let i = 0; i < merges && !isBpeDone(s); i++) s = stepBpe(s);
  return s;
}

describe("BPE", () => {
  it("starts from characters plus the boundary marker", () => {
    const s = initBpe("ab ab");
    expect(s.words).toEqual([{ symbols: ["a", "b", END], count: 2 }]);
    expect(s.vocab).toEqual(["a", "b", END].sort());
  });

  it("merges the most frequent pair first (classic low/lower/newest/widest example)", () => {
    const s = stepBpe(initBpe(CORPUS));
    // e+s occurs in newest (6) and widest (3) = 9; the next best pairs have 8 or fewer
    expect(s.merges[0]).toMatchObject({ pair: ["e", "s"], token: "es", count: 9 });
  });

  it("is pure: the input state is never mutated", () => {
    const s0 = initBpe(CORPUS);
    const snapshot = JSON.stringify(s0);
    stepBpe(s0);
    expect(JSON.stringify(s0)).toBe(snapshot);
  });

  it("each merge adds exactly one vocab entry and never increases total symbols", () => {
    let s = initBpe(CORPUS);
    const total = (x: typeof s) => x.words.reduce((n, w) => n + w.symbols.length * w.count, 0);
    for (let i = 0; i < 6; i++) {
      const next = stepBpe(s);
      expect(next.vocab.length).toBe(s.vocab.length + 1);
      expect(total(next)).toBeLessThan(total(s));
      s = next;
    }
  });

  it("stops when no pair repeats, and stepping a finished state is a no-op", () => {
    const s = train("ab cd", 50);
    expect(isBpeDone(s)).toBe(true);
    expect(bestPair(s)).toBeUndefined();
    expect(stepBpe(s)).toBe(s);
  });

  it("encode reproduces the training segmentation and round-trips the text", () => {
    const s = train(CORPUS, 10);
    const tokens = encode("lowest newest", s.merges);
    expect(tokens.join("").replaceAll(END, " ").trim()).toBe("lowest newest");
    const trained = s.words.find((w) => w.symbols.join("").startsWith("newest"))!;
    expect(encode("newest", s.merges)).toEqual(trained.symbols);
  });

  it("more merges compress seen text better", () => {
    const few = encode("newest widest", train(CORPUS, 2).merges);
    const many = encode("newest widest", train(CORPUS, 12).merges);
    expect(compression("newest widest", many)).toBeGreaterThan(compression("newest widest", few));
  });

  it("handles unseen words by falling back to smaller pieces (no crash, no loss)", () => {
    const tokens = encode("zebra", train(CORPUS, 10).merges);
    expect(tokens.join("")).toBe("zebra" + END);
  });
});
