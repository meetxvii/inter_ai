import { describe, expect, it } from "vitest";
import type { Level, QuizQuestion } from "@/lib/content/types";
import { available, buildExam, correctPosition, grade, isCorrect, lookup, percent, refKey, reshuffle, type Bank } from "./build";

const LEVELS: Level[] = ["basic", "intermediate", "advanced"];

function q(id: string, level: Level, answer = 0): QuizQuestion {
  return { type: "mcq", id, level, q: id, options: ["a", "b", "c", "d"], answer, explain: "" };
}

const bank: Bank = {
  alpha: [q("a1", "basic"), q("a2", "basic", 2), q("a3", "intermediate", 1), q("a4", "advanced", 3), q("a5", "advanced")],
  beta: [q("b1", "basic", 1), q("b2", "intermediate", 3)],
  gamma: [q("g1", "advanced", 2)],
};
const all = { slugs: ["alpha", "beta", "gamma"], levels: LEVELS };

describe("buildExam", () => {
  it("is deterministic for a seed and varies across seeds", () => {
    const a = buildExam(bank, { ...all, count: 6, seed: 7 });
    expect(buildExam(bank, { ...all, count: 6, seed: 7 })).toEqual(a);
    const orders = new Set([1, 2, 3, 4, 5].map((seed) => JSON.stringify(buildExam(bank, { ...all, count: 6, seed }))));
    expect(orders.size).toBeGreaterThan(1);
  });

  it("never repeats a question and clamps to what is available", () => {
    const exam = buildExam(bank, { ...all, count: 100, seed: 3 });
    expect(exam).toHaveLength(available(bank, all));
    expect(new Set(exam.map(refKey)).size).toBe(exam.length);
  });

  it("spreads a short exam across every selected module", () => {
    for (let seed = 0; seed < 20; seed++) {
      const slugs = new Set(buildExam(bank, { ...all, count: 3, seed }).map((i) => i.slug));
      expect(slugs).toEqual(new Set(["alpha", "beta", "gamma"]));
    }
  });

  it("filters by level and by an explicit question set", () => {
    const adv = buildExam(bank, { ...all, levels: ["advanced"], count: 10, seed: 1 });
    expect(adv.map((i) => lookup(bank, i)!.level)).toEqual(["advanced", "advanced", "advanced"]);
    const only = new Set(["alpha/a2", "beta/b2"]);
    const missed = buildExam(bank, { ...all, only, count: 10, seed: 1 });
    expect(new Set(missed.map(refKey))).toEqual(only);
  });

  it("gives every item a permutation of its options", () => {
    for (const item of buildExam(bank, { ...all, count: 9, seed: 11 })) {
      expect([...item.order].sort()).toEqual([0, 1, 2, 3]);
    }
  });
});

describe("grading", () => {
  const exam = reshuffle(bank, [{ slug: "alpha", id: "a2" }, { slug: "beta", id: "b2" }, { slug: "gamma", id: "g1" }], 5);

  it("maps the displayed position back to the original answer", () => {
    for (const item of exam) {
      const pos = correctPosition(bank, item);
      expect(item.order[pos]).toBe(lookup(bank, item)!.answer);
      expect(isCorrect(bank, item, pos)).toBe(true);
      expect(isCorrect(bank, item, (pos + 1) % 4)).toBe(false);
      expect(isCorrect(bank, item, null)).toBe(false);
    }
  });

  it("scores totals, levels and modules, and lists misses in order", () => {
    const responses = [correctPosition(bank, exam[0]), (correctPosition(bank, exam[1]) + 1) % 4, null];
    const g = grade(bank, exam, responses);
    expect(g.total).toEqual({ correct: 1, total: 3 });
    expect(percent(g.total)).toBe(33);
    expect(g.missed).toEqual([exam[1], exam[2]]);
    const first = lookup(bank, exam[0])!;
    expect(g.byLevel[first.level].correct).toBe(1);
    expect(g.bySlug[exam[0].slug]).toEqual({ correct: 1, total: 1 });
    expect(Object.values(g.byLevel).reduce((n, s) => n + s.total, 0)).toBe(3);
  });
});
