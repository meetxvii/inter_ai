import { describe, expect, it } from "vitest";
import { CORPORA, DEFAULTS, tokenizerFor, type CorpusId } from "./algo";

function train(corpus: CorpusId, maxMerges: number) {
  const a = tokenizerFor({ corpus, maxMerges });
  let s = a.init({});
  while (!a.isDone!(s)) s = a.step(s);
  return s;
}

describe("tokenizerFor", () => {
  it("stops at the merge cap", () => {
    expect(train("english", 5).merges).toHaveLength(5);
  });
  it("stops early when no pair repeats, for every corpus", () => {
    for (const id of Object.keys(CORPORA) as CorpusId[]) {
      const s = train(id, 500);
      expect(s.merges.length).toBeLessThan(500);
      expect(s.merges.length).toBeGreaterThan(0);
    }
  });
  it("keeps the corpus intact: joining symbols gives the words back", () => {
    const s = train("code", 20);
    const rebuilt = s.words.map((w) => w.symbols.join("").replace("▁", ""));
    expect([...rebuilt].sort()).toEqual([...new Set(CORPORA.code.text.toLowerCase().split(/\s+/))].sort());
  });
  it("the default run is non-trivial", () => {
    expect(train(DEFAULTS.corpus, DEFAULTS.maxMerges).merges).toHaveLength(DEFAULTS.maxMerges);
  });
});
