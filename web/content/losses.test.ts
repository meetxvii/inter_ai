/**
 * Validates every module's "Loss functions & metrics" guide (content/algorithms/<slug>/losses.ts)
 * and that each one ships an interactive lab (losslab.tsx).
 */
import { describe, expect, it } from "vitest";
import { lossLabs } from "./losslabs.generated";
import { losses } from "./losses.generated";
import { modules } from "./registry.generated";

describe("loss guides", () => {
  it("every implemented module has a guide and a lab", () => {
    const slugs = modules.map((m) => m.meta.slug);
    expect(slugs.filter((s) => !losses[s]), "missing losses.ts").toEqual([]);
    expect(slugs.filter((s) => !lossLabs[s]), "missing losslab.tsx").toEqual([]);
  });

  for (const [slug, guide] of Object.entries(losses)) {
    describe(slug, () => {
      const entries = guide.groups.flatMap((g) => g.entries);

      it("has an intro, an objective group and a metric group, 5+ entries", () => {
        expect(guide.intro.trim().length).toBeGreaterThan(20);
        expect(guide.groups.some((g) => g.kind === "objective"), "objective group").toBe(true);
        expect(guide.groups.some((g) => g.kind === "metric"), "metric group").toBe(true);
        expect(entries.length).toBeGreaterThanOrEqual(5);
        for (const g of guide.groups) expect(g.entries.length, g.title).toBeGreaterThanOrEqual(2);
      });

      it("has unique kebab-case ids", () => {
        const ids = entries.map((e) => e.id);
        expect(new Set(ids).size).toBe(ids.length);
        for (const id of ids) expect(id).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
      });

      for (const e of entries) {
        it(`${e.id}: well-formed`, () => {
          expect(e.name.trim()).not.toBe("");
          expect(e.formula.trim()).not.toBe("");
          expect(e.what.trim().length).toBeGreaterThan(20);
          expect(e.pros.length).toBeGreaterThanOrEqual(1);
          expect(e.cons.length).toBeGreaterThanOrEqual(1);
          // Inline markdown must be balanced, or InlineMd prints stray $ / ` characters.
          for (const text of [e.name, e.formula, e.what, e.useWhen ?? "", ...e.pros, ...e.cons]) {
            expect((text.match(/\$/g) ?? []).length % 2, text).toBe(0);
            expect((text.match(/`/g) ?? []).length % 2, text).toBe(0);
          }
        });
      }
    });
  }
});
