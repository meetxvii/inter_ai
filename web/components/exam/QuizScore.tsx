"use client";

import { useExamStore } from "@/lib/exam/storage";

/** Best and last score for one module's quiz, from this browser's saved results. */
export function QuizScore({ slug, compact = false }: { slug: string; compact?: boolean }) {
  const record = useExamStore().modules[slug];
  if (!record) {
    return compact ? <span className="text-sm text-ink-faint">Not taken yet</span> : null;
  }
  const text = `Best ${record.best}% · last ${record.last}% · ${record.attempts} attempt${record.attempts === 1 ? "" : "s"}`;
  return compact ? (
    <span className="text-sm text-ink-soft num">{text}</span>
  ) : (
    <p className="text-sm text-ink-soft num">
      <span className="font-semibold text-ink">Your results: </span>
      {text}
    </p>
  );
}
