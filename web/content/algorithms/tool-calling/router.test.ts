import { describe, expect, it } from "vitest";
import { REQUESTS, STYLES, route, scoreStyle, words } from "./router";

const score = (id: string) => scoreStyle(STYLES.find((s) => s.id === id)!.descriptions);

describe("toy router", () => {
  it("stems and drops filler, city names and numbers", () => {
    expect([...words("Is it raining in Tokyo? 18 plus 24")].sort()).toEqual(["plu", "rain"]);
  });

  it("has 12 requests: 4 weather, 3 time, 3 calculate, 2 none", () => {
    const count = (e: string) => REQUESTS.filter((r) => r.expected === e).length;
    expect([count("get_weather"), count("get_time"), count("calculate"), count("none")]).toEqual([4, 3, 3, 2]);
  });

  it("pins the lab's headline numbers (the 'Try this' text quotes them)", () => {
    expect(score("vague").accuracy).toBeCloseTo(5 / 12);
    expect(score("terse").accuracy).toBeCloseTo(5 / 12);
    expect(score("precise").accuracy).toBeCloseTo(6 / 12);
    expect(score("examples").accuracy).toBeCloseTo(9 / 12);
  });

  it("better descriptions never lose accuracy here, but they cost tokens", () => {
    const order = ["vague", "terse", "precise", "examples"].map(score);
    expect(order[2].accuracy).toBeGreaterThan(order[1].accuracy);
    expect(order[3].accuracy).toBeGreaterThan(order[2].accuracy);
    expect(order[3].schemaTokens).toBeGreaterThan(order[2].schemaTokens);
  });

  it("never calls a tool for the off-topic requests", () => {
    for (const s of STYLES) for (const r of REQUESTS.filter((x) => x.expected === "none")) expect(route(r.text, s.descriptions).tool).toBe("none");
  });
});
