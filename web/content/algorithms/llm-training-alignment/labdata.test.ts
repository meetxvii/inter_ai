import { describe, expect, it } from "vitest";
import { rlhfOptimum } from "@/lib/llm/alignment";
import { OBJECTIVES, scoreObjective, sftPolicy } from "./labdata";

const get = (id: string) => scoreObjective(OBJECTIVES.find((o) => o.id === id)!);

describe("alignment loss lab (numbers quoted in losses.ts)", () => {
  it("SFT reference: expected reward 1.39, 8% of mass on bad replies", () => {
    const s = get("sft").score;
    expect(s.reward).toBeCloseTo(1.39, 2);
    expect(s.badMass).toBeCloseTo(0.081, 3);
    expect(s.kl).toBeCloseTo(0, 9);
  });
  it("DPO beta=2 stays close: reward 1.70, KL 0.066", () => {
    const s = get("dpo-2").score;
    expect(s.reward).toBeCloseTo(1.7, 2);
    expect(s.kl).toBeCloseTo(0.066, 3);
    expect(s.badMass).toBeCloseTo(0.021, 3);
  });
  it("DPO beta=0.5 buys more reward for more KL: 1.94 and 0.32, entropy 0.22", () => {
    const s = get("dpo-05").score;
    expect(s.reward).toBeCloseTo(1.94, 2);
    expect(s.kl).toBeCloseTo(0.317, 3);
    expect(s.entropy).toBeCloseTo(0.22, 2);
    expect(s.badMass).toBeLessThan(0.001); // "under 0.1%" in losses.ts
  });
  it("DPO beta=0.1 collapses onto the single best reply, like maximising reward with no KL", () => {
    const d = get("dpo-01");
    expect(d.policy[0]).toBeGreaterThan(0.9999);
    expect(d.score.entropy).toBeLessThan(0.001);
    expect(get("maxr").score.reward).toBe(2);
  });
  it("trained DPO matches the closed-form RLHF optimum (so the lab's rows are not tuned artefacts)", () => {
    for (const [id, beta] of [["dpo-2", 2], ["dpo-05", 0.5]] as const) {
      const want = rlhfOptimum(sftPolicy(), beta);
      get(id).policy.forEach((p, i) => expect(p).toBeCloseTo(want[i], 3));
    }
  });
  it("lower beta monotonically raises reward and KL and lowers entropy", () => {
    const rows = ["sft", "dpo-2", "dpo-05", "dpo-01"].map((id) => get(id).score);
    for (let i = 1; i < rows.length; i++) {
      expect(rows[i].reward).toBeGreaterThan(rows[i - 1].reward);
      expect(rows[i].kl).toBeGreaterThan(rows[i - 1].kl);
      expect(rows[i].entropy).toBeLessThan(rows[i - 1].entropy);
    }
  });
});
