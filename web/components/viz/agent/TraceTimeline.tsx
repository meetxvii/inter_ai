import type { TraceEvent } from "@/lib/llm/agent/trace";

function describe(e: TraceEvent): { mark: string; title: string; detail: string } {
  switch (e.type) {
    case "user":
      return { mark: "U", title: "User", detail: e.text };
    case "llm_call": {
      const calls = e.calls ?? [];
      const what = calls.length ? `requests ${calls.length > 1 ? `${calls.length} tools in parallel` : "a tool"}: ${calls.map((c) => c.name).join(", ")}` : "answers in text";
      return { mark: "M", title: `Model turn (${e.inputTokens} in / ${e.outputTokens} out, ${e.latencyMs} ms)`, detail: what };
    }
    case "tool_result":
      return { mark: e.ok ? "✓" : "✗", title: `${e.name} ${e.ok ? "returned" : "failed"} (${e.latencyMs} ms)`, detail: e.output };
    case "memory_op":
      return { mark: "◆", title: `Memory ${e.op}`, detail: `${e.key}${e.value ? ` = ${e.value}` : ""}` };
    case "handoff":
      return { mark: "→", title: `Hand-off ${e.from} → ${e.to}`, detail: e.reason };
    case "final":
      return { mark: "F", title: "Final answer", detail: e.text };
  }
}

/** One row per trace event. Events after `cursor` are dimmed (not happened yet); the latest applied one is outlined. */
export function TraceTimeline({ events, cursor, label = "Trace timeline" }: { events: TraceEvent[]; cursor: number; label?: string }) {
  return (
    <ol aria-label={`${label}: ${Math.min(cursor, events.length)} of ${events.length} events shown`} className="flex flex-col gap-1.5">
      {events.map((e, i) => {
        const d = describe(e);
        const seen = i < cursor;
        const current = i === cursor - 1;
        return (
          <li
            key={i}
            aria-current={current ? "step" : undefined}
            className={`flex gap-3 rounded border px-3 py-1.5 text-sm ${current ? "border-[var(--ink)]" : "border-rule"} ${seen ? "" : "opacity-40"}`}
          >
            <span className={`w-4 shrink-0 text-center font-semibold ${e.type === "tool_result" && !e.ok ? "text-bwd" : "text-ink-soft"}`} aria-hidden="true">
              {d.mark}
            </span>
            <span className="min-w-0">
              <span className="block font-semibold">{d.title}</span>
              <span className="block break-words text-ink-soft">{d.detail}</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}
