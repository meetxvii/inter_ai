/**
 * Validates every module's MCQ bank (content/algorithms/<slug>/quiz.ts).
 * Options are shuffled at display time, so positional wording is banned.
 */
import { describe, expect, it } from "vitest";
import { LEVELS } from "@/lib/exam/build";
import { quizzes } from "./quizzes.generated";
import { modules } from "./registry.generated";

const MIN_QUESTIONS = 15;
const MIN_PER_LEVEL = 3;
const POSITIONAL = /\b(all|none|both|neither) of (the )?(above|these|the options)\b|\b(options?|answers?) [A-D]\b/i;

describe("quiz banks", () => {
  it("every implemented module has a quiz", () => {
    const missing = modules.map((m) => m.meta.slug).filter((s) => !quizzes[s]);
    expect(missing).toEqual([]);
  });

  for (const [slug, bank] of Object.entries(quizzes)) {
    describe(slug, () => {
      it(`has at least ${MIN_QUESTIONS} questions, ${MIN_PER_LEVEL}+ per level`, () => {
        expect(bank.length).toBeGreaterThanOrEqual(MIN_QUESTIONS);
        for (const level of LEVELS) {
          expect(bank.filter((q) => q.level === level).length, level).toBeGreaterThanOrEqual(MIN_PER_LEVEL);
        }
      });

      // Test-wise learners pick the longest option. Keep the right answer from giving itself away.
      it("does not make the correct option the longest one most of the time", () => {
        const longest = bank.filter((q) => {
          const len = q.options.map((o) => o.length);
          return len.every((l, i) => i === q.answer || l < len[q.answer]);
        }).length;
        expect(longest / bank.length).toBeLessThanOrEqual(0.4);
      });

      it("has unique kebab-case ids and unique question text", () => {
        const ids = bank.map((q) => q.id);
        expect(new Set(ids).size).toBe(ids.length);
        for (const id of ids) expect(id).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
        expect(new Set(bank.map((q) => q.q)).size).toBe(bank.length);
      });

      for (const q of bank) {
        it(`${q.id}: well-formed`, () => {
          expect(q.type).toBe("mcq");
          expect(q.q.trim()).not.toBe("");
          expect(q.explain.trim().length).toBeGreaterThan(10);
          expect(q.options).toHaveLength(4);
          expect(new Set(q.options.map((o) => o.trim().toLowerCase())).size).toBe(4);
          for (const o of q.options) {
            expect(o.trim()).not.toBe("");
            expect(o, "options are shuffled: no positional wording").not.toMatch(POSITIONAL);
          }
          expect(Number.isInteger(q.answer) && q.answer >= 0 && q.answer < q.options.length).toBe(true);
          // Inline markdown must be balanced, or InlineMd prints stray $ / ` characters.
          for (const text of [q.q, q.explain, ...q.options]) {
            expect((text.match(/\$/g) ?? []).length % 2, text).toBe(0);
            expect((text.match(/`/g) ?? []).length % 2, text).toBe(0);
          }
        });
      }
    });
  }
});
