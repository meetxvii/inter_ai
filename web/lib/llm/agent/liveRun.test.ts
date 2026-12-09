import { describe, expect, it } from "vitest";
import { parseLiveInput, runLive, type GenerateLike } from "./liveRun";

type Reply = { functionCalls?: { id?: string; name: string; args: object }[]; text?: string };

function fake(replies: Reply[]): GenerateLike {
  let i = 0;
  return {
    models: {
      generateContent: (async () => {
        const r = replies[Math.min(i++, replies.length - 1)];
        return { ...r, usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 }, candidates: [{ content: { role: "model", parts: [{ text: r.text ?? "" }] } }] };
      }) as unknown as GenerateLike["models"]["generateContent"],
    },
  };
}

describe("parseLiveInput", () => {
  it("clamps turns, trims text and drops unknown tools", () => {
    const r = parseLiveInput({ prompt: "  hi  ", maxTurns: 99, tools: [{ name: "get_weather" }, { name: "rm_rf" }] });
    expect(r).toEqual({ prompt: "hi", maxTurns: 6, tools: [{ name: "get_weather", description: undefined }] });
  });
  it("rejects an empty prompt", () => {
    expect(typeof parseLiveInput({ prompt: "  " })).toBe("string");
  });
});

describe("runLive", () => {
  const input = { prompt: "Weather in Paris?", tools: [{ name: "get_weather" }], maxTurns: 4 };

  it("runs the tool loop and ends with a final answer", async () => {
    const t = await runLive(input, { apiKey: "k", model: "m", client: fake([{ functionCalls: [{ id: "1", name: "get_weather", args: { city: "Paris" } }] }, { text: "Rainy, 18°C." }]) });
    expect(t.events.map((e) => e.type)).toEqual(["user", "llm_call", "tool_result", "llm_call", "final"]);
    expect(t.events[2]).toMatchObject({ ok: true, output: "18°C, light rain" });
  });

  it("treats a tool the learner disabled as unknown, and caps runaway loops", async () => {
    const t = await runLive({ ...input, tools: [], maxTurns: 2 }, { apiKey: "k", model: "m", client: fake([{ functionCalls: [{ id: "1", name: "get_weather", args: { city: "Paris" } }] }]) });
    expect(t.events.filter((e) => e.type === "tool_result").every((e) => e.type === "tool_result" && !e.ok)).toBe(true);
    expect(t.events.at(-1)).toMatchObject({ type: "final" });
    expect((t.events.at(-1) as { text: string }).text).toMatch(/stopped after 2 turns/);
  });
});
