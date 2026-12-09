import { describe, expect, it } from "vitest";
import { POLICIES, scorePolicy } from "./labdata";

const score = (id: string) => scorePolicy(POLICIES.find((p) => p.id === id)!);

describe("inference loss lab (numbers quoted in losses.ts)", () => {
  it("a cache cuts tokens processed from 259,900 to 1,399 for one request", () => {
    expect(score("none").processed).toBe(259_900);
    expect(score("kv").processed).toBe(1_399);
    expect(score("none").pairsM).toBeCloseTo(169.33, 1);
    expect(score("kv").pairsM).toBeCloseTo(0.98, 2);
  });
  it("memory levers multiply capacity: 29 -> 117 -> 234 -> 816 requests in 20 GiB", () => {
    expect(["kv", "gqa", "int8", "prefix"].map((id) => score(id).capacity)).toEqual([29, 117, 234, 816]);
  });
  it("bytes per token: 0.5 MiB, then a quarter, then half again", () => {
    expect(["kv", "gqa", "int8"].map((id) => score(id).bytesPerToken)).toEqual([524_288, 131_072, 65_536]);
  });
  it("prefix sharing only changes work for the unique part of the request", () => {
    expect(score("prefix").processed).toBe(399);
    expect(score("prefix").pairsM).toBeLessThan(score("int8").pairsM);
  });
  it("no cache stores nothing, so capacity is not memory-bound", () => {
    expect(Number.isNaN(score("none").bytesPerToken)).toBe(true);
    expect(Number.isNaN(score("none").capacity)).toBe(true);
  });
});
