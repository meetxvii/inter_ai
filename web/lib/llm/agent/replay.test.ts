import { describe, expect, it } from "vitest";
import { replayFor } from "./replay";
import { isAgentTrace, type AgentTrace } from "./trace";

const trace: AgentTrace = {
  title: "parallel calls",
  note: "two tools in one turn",
  tools: { weather: "Get weather", time: "Get time" },
  events: [
    { type: "user", text: "Weather and time in Paris?" },
    {
      type: "llm_call",
      model: "m",
      inputTokens: 100,
      outputTokens: 20,
      latencyMs: 400,
      calls: [
        { id: "a", name: "weather", args: { city: "Paris" } },
        { id: "b", name: "time", args: { city: "Paris" } },
      ],
    },
    { type: "tool_result", callId: "a", name: "weather", ok: true, output: "18C, rain", latencyMs: 50 },
    { type: "tool_result", callId: "b", name: "time", ok: false, output: "timeout", latencyMs: 2000 },
    { type: "final", text: "18C and raining; time unavailable." },
  ],
};

describe("replayFor", () => {
  const algo = replayFor(trace);

  it("applies one event per step and tracks pending parallel calls", () => {
    let s = algo.init({});
    s = algo.step(s);
    s = algo.step(s);
    expect(s.pending).toEqual(["a", "b"]);
    expect(s.llmCalls).toBe(1);
    s = algo.step(s);
    expect(s.pending).toEqual(["b"]);
    expect(s.toolCalls).toBe(1);
  });

  it("is pure: the previous state is never mutated", () => {
    const s0 = algo.init({});
    const s1 = algo.step(s0);
    expect(s0.cursor).toBe(0);
    expect(s0.messages).toHaveLength(0);
    expect(s1.messages).toHaveLength(1);
  });

  it("reaches done with totals and stays done", () => {
    let s = algo.init({});
    while (!algo.isDone!(s)) s = algo.step(s);
    expect(s.cursor).toBe(trace.events.length);
    expect(s.inputTokens).toBe(100);
    expect(s.outputTokens).toBe(20);
    expect(s.elapsedMs).toBe(400 + 50 + 2000);
    expect(s.messages.at(-1)?.label).toBe("final answer");
    expect(algo.step(s).cursor).toBe(s.cursor);
  });
});

describe("isAgentTrace", () => {
  it("accepts a trace and rejects junk", () => {
    expect(isAgentTrace(trace)).toBe(true);
    expect(isAgentTrace({ title: "x" })).toBe(false);
    expect(isAgentTrace(null)).toBe(false);
  });
});
