import { describe, expect, it } from "vitest";
import traces from "@/content/algorithms/tool-calling/traces.json";
import { runDemoTool } from "./demoTools";
import { replayFor } from "./replay";
import { isAgentTrace, type AgentTrace, type ToolCall } from "./trace";

describe("tool-calling traces.json", () => {
  const all = traces as unknown as AgentTrace[];
  it("has valid traces that replay to the end", () => {
    expect(all.length).toBe(3);
    for (const t of all) {
      expect(isAgentTrace(t)).toBe(true);
      const algo = replayFor(t);
      let s = algo.init({});
      while (!algo.isDone!(s)) s = algo.step(s);
      expect(s.pending).toEqual([]);
      expect(t.events.at(-1)?.type).toBe("final");
    }
  });
  it("tool results agree with the real demo tools (recorded and live must match)", () => {
    for (const t of all) {
      const calls = new Map<string, ToolCall>();
      for (const e of t.events) {
        if (e.type === "llm_call") e.calls?.forEach((c) => calls.set(c.id, c));
        if (e.type === "tool_result") {
          const c = calls.get(e.callId)!;
          expect(runDemoTool(c.name, c.args)).toEqual({ ok: e.ok, output: e.output });
        }
      }
    }
  });
});
