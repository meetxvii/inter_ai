import { describe, expect, it } from "vitest";
import { DEFAULTS, beatsFor, inputTokens, loopFor, SCENARIOS } from "./algo";

describe("beatsFor", () => {
  it("wraps every scenario as prompt, (reply, check[, feedback])*, result", () => {
    for (const s of SCENARIOS) {
      const { beats } = beatsFor({ scenario: s.id, retries: 2, tolerant: true });
      expect(beats[0].kind).toBe("prompt");
      expect(beats.at(-1)?.kind).toBe("result");
      expect(beats.filter((b) => b.kind === "reply").length).toBe(beats.filter((b) => b.kind === "check").length);
    }
  });
  it("the default scenario fails once, sends feedback, then succeeds", () => {
    const { beats, result } = beatsFor(DEFAULTS);
    expect(result.ok).toBe(true);
    expect(beats.map((b) => b.kind)).toEqual(["prompt", "reply", "check", "feedback", "reply", "check", "result"]);
  });
  it("retries re-send the failed reply and feedback, so input tokens grow faster than the number of calls", () => {
    const { beats } = beatsFor({ scenario: "enum", retries: 3, tolerant: true });
    const replies = beats.filter((b) => b.kind === "reply").length;
    const one = inputTokens(beats, beats.findIndex((b) => b.kind === "reply") + 1);
    expect(inputTokens(beats, beats.length)).toBeGreaterThan(one * replies);
  });
});

describe("loopFor", () => {
  it("steps one beat at a time to the end and is pure", () => {
    const a = loopFor(DEFAULTS);
    const s0 = a.init({});
    expect(a.step(s0)).toEqual({ cursor: 1 });
    expect(s0).toEqual({ cursor: 0 });
    let s = s0;
    let n = 0;
    while (!a.isDone!(s)) {
      s = a.step(s);
      n++;
    }
    expect(n).toBe(beatsFor(DEFAULTS).beats.length);
  });
});
