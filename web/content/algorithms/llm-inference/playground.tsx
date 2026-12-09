"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { useStepper } from "@/lib/engine/useStepper";
import { useHydrated } from "@/lib/viz/useHydrated";
import { KV_DEFAULTS, MODEL_7B, kvBytesPerToken, kvFor, passCost, type KvParams } from "./algo";

const MIB = 1024 ** 2;

export default function Playground() {
  const [params, setParams] = useState<KvParams>(KV_DEFAULTS);
  const set = <K extends keyof KvParams>(key: K) => (value: KvParams[K]) => setParams((p) => ({ ...p, [key]: value }));
  const algo = useMemo(() => kvFor(params), [params]);
  const run = useStepper(algo, params, { initialSpeed: 1 });
  const s = run.state;
  const hydrated = useHydrated();

  const curves = useMemo(() => {
    const make = (cache: boolean) => {
      let acc = 0;
      return Array.from({ length: params.generate }, (_, k) => ({ x: k + 1, y: (acc += passCost(k, params.promptLen, cache).processed) }));
    };
    return [
      { label: "No cache", data: make(false), dash: "4 3" },
      { label: "KV cache", data: make(true) },
    ];
  }, [params.generate, params.promptLen]);

  const bytes = kvBytesPerToken(MODEL_7B);
  const memMiB = params.cache ? (s.context * bytes * params.batch) / MIB : 0;
  const cells = Array.from({ length: params.windowLen }, (_, i) => {
    if (i >= s.context) return "empty" as const;
    return i >= s.context - s.lastProcessed ? ("fresh" as const) : ("reused" as const);
  });

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Toggle label="KV cache" checked={params.cache} onChange={set("cache")} />
            <Select label="Prompt tokens" value={params.promptLen} options={[8, 12, 16]} onChange={set("promptLen")} />
            <Select label="Tokens to generate" value={params.generate} options={[8, 12, 16]} onChange={set("generate")} />
            <Select label="Concurrent requests" value={params.batch} options={[1, 4, 16]} onChange={set("batch")} />
          </>
        }
        main={
          <div className="flex flex-col gap-4">
            <div aria-label={`Context of ${s.context} tokens: ${s.lastProcessed} computed in the last pass, ${Math.max(0, s.context - s.lastProcessed)} reused from the cache`}>
              <h3 className="rail-heading">Context window (one square per token position)</h3>
              <div className="grid grid-cols-[repeat(16,minmax(0,1fr))] gap-1">
                {cells.map((c, i) => (
                  <span
                    key={i}
                    title={`position ${i + 1}${i < params.promptLen ? " (prompt)" : ""}`}
                    className={`aspect-square rounded-sm border ${c === "fresh" ? "border-[var(--ink)] bg-[var(--ink)]" : c === "reused" ? "border-rule bg-[var(--rule)]" : "border-rule"} ${i < params.promptLen ? "border-b-4 border-b-[var(--ink-faint)]" : ""}`}
                  />
                ))}
              </div>
              <p className="mt-2 flex flex-wrap gap-x-4 text-xs text-ink-soft">
                <span>■ computed this pass</span>
                <span>▪ read from cache</span>
                <span>□ not yet</span>
                <span>Thick bottom edge = prompt token</span>
              </p>
            </div>
            <Stats>
              <Stat label="Forward pass" value={`${s.pass} / ${params.generate}`} />
              <Stat label="Tokens computed this pass" value={String(s.lastProcessed)} />
              <Stat label="Tokens computed in total" value={String(s.processed)} />
            </Stats>
            <Note>
              {s.pass === 0
                ? "Press Step. Pass 1 is the prefill: the whole prompt is read at once."
                : params.cache
                  ? `With the cache each new token computes one position and reads the other ${s.context - 1}. KV memory now: ${memMiB.toFixed(1)} MiB for a 7B-class model.`
                  : `Without the cache every pass recomputes all ${s.context} positions, even though earlier ones cannot change.`}
            </Note>
          </div>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Cumulative tokens computed</h3>
              {hydrated && <SeriesChart series={curves} height={150} markerX={Math.max(1, s.pass)} xLabel="forward pass" label="Cumulative tokens computed, with and without a KV cache" />}
            </div>
            <p className="text-xs text-ink-soft">
              Cost of the cache is memory: {(bytes / 1024).toFixed(0)} KiB per token (32 layers, 32 heads, fp16). At 8,192 tokens that is {((bytes * 8192) / 1024 ** 3).toFixed(0)} GiB per request.
            </p>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Pass" />}
      />
    </PlaygroundFrame>
  );
}
