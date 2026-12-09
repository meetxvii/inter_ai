import type { ContextMessage } from "@/lib/llm/agent/trace";

const ROLE_STYLE: Record<ContextMessage["role"], string> = {
  user: "border-rule bg-transparent",
  assistant: "border-[var(--fwd)] bg-[var(--fwd-wash)]",
  tool: "border-rule bg-[var(--rule)]/30",
};

/** The conversation the model would see on its next turn, plus a token budget bar. Newest message last. */
export function ContextWindowView({ messages, budget = 1000, label = "Context window" }: { messages: ContextMessage[]; budget?: number; label?: string }) {
  const used = messages.reduce((n, m) => n + m.tokens, 0);
  const pct = Math.min(100, Math.round((used / budget) * 100));
  return (
    <div role="group" aria-label={`${label}: ${messages.length} messages, about ${used} of ${budget} tokens`}>
      <div className="mb-1 flex justify-between text-xs text-ink-faint">
        <span>{label}</span>
        <span>
          ~{used} / {budget} tokens
        </span>
      </div>
      <div className="mb-3 h-1.5 w-full overflow-hidden rounded-full bg-[var(--rule)]" aria-hidden="true">
        <div className="h-full bg-[var(--ink-soft)]" style={{ width: `${pct}%` }} />
      </div>
      <ol className="flex max-h-96 flex-col gap-2 overflow-y-auto">
        {messages.length === 0 && <li className="text-sm text-ink-soft">Empty. Press Step to send the first message.</li>}
        {messages.map((m, i) => (
          <li key={i} className={`rounded border-l-4 px-3 py-2 text-sm ${ROLE_STYLE[m.role]}`}>
            <div className="mb-0.5 flex justify-between text-xs font-semibold text-ink-soft">
              <span>{m.label}</span>
              <span className="font-normal text-ink-faint">{m.tokens} tok</span>
            </div>
            <pre className="whitespace-pre-wrap break-words font-sans text-sm">{m.text}</pre>
          </li>
        ))}
      </ol>
    </div>
  );
}
