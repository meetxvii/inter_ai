"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { ContextWindowView } from "@/components/viz/agent/ContextWindowView";
import { TraceTimeline } from "@/components/viz/agent/TraceTimeline";
import { DEMO_TOOLS } from "@/lib/llm/agent/demoTools";
import { replayFor } from "@/lib/llm/agent/replay";
import { isAgentTrace, type AgentTrace } from "@/lib/llm/agent/trace";
import { useStepper } from "@/lib/engine/useStepper";
import recorded from "./traces.json";

const RECORDED = recorded as unknown as AgentTrace[];
const EMPTY: AgentTrace = { title: "No live run yet", note: "Write a prompt and press Run live.", tools: {}, events: [] };

type Mode = "recorded" | "live";
type LiveState = { status: "idle" | "running" | "error"; trace: AgentTrace | null; error: string; runs: number };

export default function Playground() {
  const [mode, setMode] = useState<Mode>("recorded");
  const [recIdx, setRecIdx] = useState(0);
  const [prompt, setPrompt] = useState("What's the weather in Lima, and what time is it there?");
  const [maxTurns, setMaxTurns] = useState(4);
  const [enabled, setEnabled] = useState<Record<string, boolean>>(() => Object.fromEntries(DEMO_TOOLS.map((t) => [t.name, true])));
  const [descriptions, setDescriptions] = useState<Record<string, string>>(() => Object.fromEntries(DEMO_TOOLS.map((t) => [t.name, t.description])));
  const [live, setLive] = useState<LiveState>({ status: "idle", trace: null, error: "", runs: 0 });

  const trace = mode === "recorded" ? RECORDED[recIdx] : (live.trace ?? EMPTY);
  const algo = useMemo(() => replayFor(trace), [trace]);
  // Params only identify the source: a new trace resets the run.
  const run = useStepper(algo, { source: mode === "recorded" ? `rec-${recIdx}` : `live-${live.runs}` }, { initialSpeed: 1 });
  const s = run.state;

  async function runLive() {
    setLive((l) => ({ ...l, status: "running", error: "" }));
    try {
      const res = await fetch("/api/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          maxTurns,
          tools: DEMO_TOOLS.filter((t) => enabled[t.name]).map((t) => ({ name: t.name, description: descriptions[t.name] })),
        }),
      });
      const body: unknown = await res.json();
      if (!res.ok) throw new Error((body as { error?: string }).error ?? `HTTP ${res.status}`);
      if (!isAgentTrace(body)) throw new Error("The server returned something that is not a trace.");
      setLive((l) => ({ status: "idle", trace: body, error: "", runs: l.runs + 1 }));
    } catch (err) {
      setLive((l) => ({ ...l, status: "error", error: err instanceof Error ? err.message : String(err) }));
    }
  }

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Source" value={mode} options={["recorded", "live"] as const} onChange={setMode} format={(m) => (m === "recorded" ? "Recorded (no key)" : "Live (Gemini)")} />
            {mode === "recorded" ? (
              <Select label="Scenario" value={recIdx} options={RECORDED.map((_, i) => i)} onChange={setRecIdx} format={(i) => RECORDED[i].title} />
            ) : (
              <>
                <label className="flex flex-col gap-1">
                  <span className="field-label">Prompt</span>
                  <textarea className="select min-h-20" value={prompt} maxLength={500} onChange={(e) => setPrompt(e.target.value)} />
                </label>
                <Select label="Turn cap" value={maxTurns} options={[1, 2, 3, 4, 6]} onChange={setMaxTurns} />
                {DEMO_TOOLS.map((t) => (
                  <div key={t.name} className="col-span-2 flex flex-col gap-1 lg:col-span-1">
                    <Toggle label={t.name} checked={enabled[t.name]} onChange={(v) => setEnabled((e) => ({ ...e, [t.name]: v }))} />
                    {enabled[t.name] && (
                      <textarea
                        className="select min-h-16 text-xs"
                        aria-label={`Description of ${t.name}`}
                        value={descriptions[t.name]}
                        maxLength={300}
                        onChange={(e) => setDescriptions((d) => ({ ...d, [t.name]: e.target.value }))}
                      />
                    )}
                  </div>
                ))}
                <button className="btn btn-primary" onClick={runLive} disabled={live.status === "running" || !prompt.trim()}>
                  {live.status === "running" ? "Running…" : "Run live"}
                </button>
              </>
            )}
          </>
        }
        main={
          <div className="flex flex-col gap-4">
            <h3 className="rail-heading">{trace.title}</h3>
            <Note tone={live.status === "error" && mode === "live" ? "warn" : "soft"}>
              {mode === "live" && live.status === "error" ? `Live run failed: ${live.error}` : trace.note}
            </Note>
            <ContextWindowView messages={s.messages} budget={600} label="What the model sees next turn" />
            <Stats>
              <Stat label="Model turns" value={String(s.llmCalls)} />
              <Stat label="Tool calls done" value={String(s.toolCalls)} />
              <Stat label="Waiting on" value={s.pending.length ? `${s.pending.length} result${s.pending.length > 1 ? "s" : ""}` : "nothing"} />
              <Stat label="Tokens in / out" value={`${s.inputTokens} / ${s.outputTokens}`} />
              <Stat label="Elapsed" value={`${(s.elapsedMs / 1000).toFixed(1)} s`} />
            </Stats>
          </div>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Trace</h3>
              {trace.events.length ? <TraceTimeline events={trace.events} cursor={s.cursor} /> : <Note>Nothing to show yet.</Note>}
            </div>
            <div>
              <h3 className="rail-heading">Tools the model was offered</h3>
              <ul className="text-sm">
                {Object.entries(trace.tools).map(([name, desc]) => (
                  <li key={name} className="border-t border-rule py-1">
                    <span className="font-semibold">{name}</span>
                    <span className="block text-xs text-ink-soft">{desc}</span>
                  </li>
                ))}
              </ul>
            </div>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Event" />}
      />
    </PlaygroundFrame>
  );
}
