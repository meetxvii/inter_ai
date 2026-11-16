import { InlineMd } from "@/components/InlineMd";
import type { InterviewQA as QA, Level } from "@/lib/content/types";

const LEVEL_LABEL: Record<Level, string> = {
  basic: "Basic",
  intermediate: "Intermediate",
  advanced: "Advanced",
};

export function InterviewQA({ items }: { items: QA[] }) {
  if (items.length === 0) return null;
  return (
    <div className="border-b border-rule">
      {items.map((item) => (
        <details key={item.q} className="qa-item">
          <summary>
            <span>
              <InlineMd text={item.q} />
              <span className="ml-3 align-middle text-xs font-medium text-ink-faint">{LEVEL_LABEL[item.level]}</span>
            </span>
          </summary>
          <div className="qa-answer">
            <InlineMd text={item.a} />
          </div>
        </details>
      ))}
    </div>
  );
}
