import { describe, expect, it } from "vitest";
import { getModules, getQuiz } from "@/lib/content";
import { buildTutorContext, tutorContextFiles } from "./context";

describe("tutor static context", () => {
  const modules = getModules();

  it.each(modules.map((m) => m.meta.slug))("%s: includes the page source", (slug) => {
    const ctx = buildTutorContext(slug);
    const files = tutorContextFiles(slug);
    expect(files).toContain("meta.ts");
    expect(files).toContain("index.mdx");
    for (const f of files) expect(ctx).toContain(`<file name="${f}"`);
    // Every explainer video is listed by title.
    for (const s of modules.find((m) => m.meta.slug === slug)!.meta.scenes) expect(ctx).toContain(s.title);
    // Big but bounded: the whole module folder, not the whole site.
    expect(ctx.length).toBeLessThan(250_000);
  });

  it.each(modules.map((m) => m.meta.slug))("%s: never leaks the quiz", (slug) => {
    const ctx = buildTutorContext(slug);
    expect(ctx).not.toContain('<file name="quiz.ts"');
    for (const q of getQuiz(slug)) {
      // Long explanations are distinctive; short ones may legitimately echo the page text.
      if (q.explain && q.explain.length > 80) expect(ctx).not.toContain(q.explain);
    }
  });

  it("rejects unknown slugs", () => {
    expect(() => buildTutorContext("no-such-algorithm")).toThrow(/Unknown algorithm/);
  });
});
