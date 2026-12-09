import { describe, expect, it } from "vitest";
import { ALIGN_DEFAULTS, alignFor } from "./algo";

describe("alignment module defaults", () => {
  it("run through pretrain, SFT and DPO in order", () => {
    const a = alignFor(ALIGN_DEFAULTS);
    let s = a.init({});
    const phases: string[] = [];
    while (!a.isDone!(s)) {
      s = a.step(s);
      if (phases.at(-1) !== s.phase) phases.push(s.phase);
    }
    expect(phases).toEqual(["pretrain", "sft", "dpo"]);
  });
});
