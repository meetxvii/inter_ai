"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { DEFAULTS, PERSON_SCHEMA, SCENARIOS, beatsFor, inputTokens, loopFor, type Beat, type Params } from "./algo";

function BeatView({ b }: { b: Beat }) {
  switch (b.kind) {
    case "prompt":
      return (
        <li className="rounded border border-rule px-3 py-2 text-sm">
          <span className="block text-xs font-semibold text-ink-soft">Prompt (with the schema)</span>
          {b.text}
        </li>
      );
    case "reply":
      return (
        <li className="rounded border-l-4 border-[var(--fwd)] bg-[var(--fwd-wash)] px-3 py-2 text-sm">
          <span className="block text-xs font-semibold text-ink-soft">Model reply, attempt {b.attempt}</span>
          <pre className="whitespace-pre-wrap break-words font-mono text-xs">{b.raw}</pre>
        </li>
      );
    case "check":
      return (
        <li className="rounded border border-rule px-3 py-2 text-sm" aria-label={`Attempt ${b.attempt} check: ${b.ok ? "passed" : "failed"}`}>
          <span className={`block text-xs font-semibold ${b.ok ? "text-ink-soft" : "text-bwd"}`}>
            Check {b.attempt}: {b.ok ? "✓ valid" : `✗ ${b.detail}`}
          </span>
          {b.repairs.length > 0 && <span className="block text-xs text-ink-soft">Repaired: {b.repairs.join("; ")}.</span>}
          {b.errors.map((e) => (
            <span key={e} className="block font-mono text-xs">
              {e}
            </span>
          ))}
        </li>
      );
    case "feedback":
      return (
        <li className="rounded border border-rule bg-[var(--rule)]/30 px-3 py-2 text-sm">
          <span className="block text-xs font-semibold text-ink-soft">Sent back to the model</span>
          <pre className="whitespace-pre-wrap font-mono text-xs">{b.text}</pre>
        </li>
      );
    case "result":
      return (
        <li className={`rounded border px-3 py-2 text-sm font-semibold ${b.ok ? "border-[var(--ink)]" : "border-[var(--bwd)] text-bwd"}`}>
          {b.ok ? "✓ Result: " : "✗ "}
          <span className="font-mono text-xs font-normal">{b.text}</span>
        </li>
      );
  }
}

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const algo = useMemo(() => loopFor(params), [params]);
  const run = useStepper(algo, params, { initialSpeed: 1 });
  const { beats, result } = useMemo(() => beatsFor(params), [params]);
  const shown = beats.slice(0, run.state.cursor);
  const scenario = SCENARIOS.find((s) => s.id === params.scenario)!;
  const calls = shown.filter((b) => b.kind === "reply").length;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Scripted scenario" value={params.scenario} options={SCENARIOS.map((s) => s.id)} onChange={set("scenario")} format={(id) => SCENARIOS.find((s) => s.id === id)!.label} />
            <Select label="Retries allowed" value={params.retries} options={[0, 1, 2, 3]} onChange={set("retries")} />
            <Toggle label="Tolerant parser (strip fences and prose)" checked={params.tolerant} onChange={set("tolerant")} />
          </>
        }
        main={
          <div className="flex flex-col gap-3">
            <Note>{scenario.note} These replies are scripted examples in realistic shapes, not live model output.</Note>
            <ol className="flex flex-col gap-2" aria-label="The validate-and-retry loop">
              {shown.length === 0 && <li className="text-sm text-ink-soft">Press Step to send the prompt.</li>}
              {shown.map((b, i) => (
                <BeatView key={i} b={b} />
              ))}
            </ol>
            <Stats>
              <Stat label="Model calls so far" value={String(calls)} />
              <Stat label="Input tokens sent" value={String(inputTokens(beats, run.state.cursor))} />
              <Stat label="Final outcome" value={run.state.cursor >= beats.length ? (result.ok ? "valid" : "error") : "…"} />
            </Stats>
          </div>
        }
        side={
          <div aria-label="JSON schema the reply must satisfy">
            <h3 className="rail-heading">Schema the reply must satisfy</h3>
            <pre className="overflow-x-auto rounded border border-rule p-3 font-mono text-xs leading-snug">{JSON.stringify(PERSON_SCHEMA, null, 2)}</pre>
            <p className="mt-2 text-xs text-ink-soft">The validator checks type, enum, range and required fields. Its error messages are what the retry sends back, so they must say exactly what to fix.</p>
          </div>
        }
        transport={<PlayerControls run={run} stepLabel="Beat" />}
      />
    </PlaygroundFrame>
  );
}
