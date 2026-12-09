import { describe, expect, it } from "vitest";
import { BUDGETS, scoreBudget } from "./labdata";

describe("tokenization loss lab", () => {
  const s = BUDGETS.map(scoreBudget);

  it("pins the numbers quoted in losses.ts 'Try this'", () => {
    expect(s.map((x) => x.merges)).toEqual([0, 4, 8, 16, 32, 47]);
    expect(s[0]).toMatchObject({ vocab: 27, trainTokens: 300, heldTokens: 66 });
    expect(s[0].heldCharsPerToken).toBeCloseTo(1);
    expect(s[5]).toMatchObject({ vocab: 74, trainTokens: 89, heldTokens: 32 });
    expect(s[5].heldCharsPerToken).toBeCloseTo(2.06, 2);
    expect(s[5].heldSingleChar).toBeCloseTo(0.625);
  });

  it("every merge budget shortens (or keeps) both texts and raises compression", () => {
    for (let i = 1; i < s.length; i++) {
      expect(s[i].trainTokens).toBeLessThan(s[i - 1].trainTokens);
      expect(s[i].heldTokens).toBeLessThanOrEqual(s[i - 1].heldTokens);
      expect(s[i].heldCharsPerToken).toBeGreaterThanOrEqual(s[i - 1].heldCharsPerToken);
    }
  });

  it("held-out text compresses less than the training text (the merges were learned on the latter)", () => {
    const last = s[s.length - 1];
    expect(s[0].trainTokens / last.trainTokens).toBeGreaterThan(s[0].heldTokens / last.heldTokens);
  });
});
