import { describe, expect, it } from "vitest";
import { evaluate, runDemoTool } from "./demoTools";

describe("evaluate", () => {
  it("respects precedence, parentheses, unary minus and decimals", () => {
    expect(evaluate("2+3*4")).toBe(14);
    expect(evaluate("(18+24)/2")).toBe(21);
    expect(evaluate("-3+5")).toBe(2);
    expect(evaluate("1.5*2")).toBe(3);
  });
  it("rejects anything that is not arithmetic", () => {
    for (const bad of ["process.exit()", "2**3", "1/0", "(1+2", "", "alert(1)"]) expect(() => evaluate(bad)).toThrow();
  });
});

describe("runDemoTool", () => {
  it("answers known cities and fails clearly on typos", () => {
    expect(runDemoTool("get_weather", { city: "Paris" })).toEqual({ ok: true, output: "18°C, light rain" });
    expect(runDemoTool("get_weather", { city: "Pariss" }).ok).toBe(false);
    expect(runDemoTool("get_time", { city: "Tokyo" }).output).toBe("21:00");
    expect(runDemoTool("get_time", { city: "Lima" }).output).toBe("07:00");
  });
  it("reports calculator errors instead of throwing, and unknown tools", () => {
    expect(runDemoTool("calculate", { expression: "(18+24)/2" })).toEqual({ ok: true, output: "21" });
    expect(runDemoTool("calculate", { expression: "1/0" }).ok).toBe(false);
    expect(runDemoTool("nope", {}).ok).toBe(false);
  });
});
