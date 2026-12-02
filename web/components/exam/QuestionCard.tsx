"use client";

import Link from "next/link";
import { InlineMd } from "@/components/InlineMd";
import type { Level, QuizQuestion } from "@/lib/content/types";
import type { ExamItem } from "@/lib/exam/build";

export const LEVEL_LABEL: Record<Level, string> = {
  basic: "Basic",
  intermediate: "Intermediate",
  advanced: "Advanced",
};

const KEYS = ["1", "2", "3", "4", "5", "6"];

/**
 * One MCQ. `chosen` is the displayed position. With `reveal`, the correct option gets ✓,
 * a wrong pick gets ✗ and the explanation shows. Colour always comes with a mark.
 */
export function QuestionCard({
  question,
  item,
  chosen,
  reveal,
  onPick,
  number,
  total,
  moduleTitle,
}: {
  question: QuizQuestion;
  item: ExamItem;
  chosen: number | null;
  reveal: boolean;
  onPick?: (position: number) => void;
  number: number;
  total: number;
  /** Shown in mixed exams, and linked in review. */
  moduleTitle?: string;
}) {
  const correct = item.order.indexOf(question.answer);
  const headingId = `q-${item.slug}-${item.id}`;

  return (
    <section aria-labelledby={headingId}>
      <p className="text-sm text-ink-faint">
        <span className="num">
          Question {number} of {total}
        </span>
        <span aria-hidden="true"> · </span>
        {LEVEL_LABEL[question.level]}
        {moduleTitle && (
          <>
            <span aria-hidden="true"> · </span>
            {moduleTitle}
          </>
        )}
      </p>
      <h3 id={headingId} className="mt-2 text-xl font-semibold leading-snug">
        <InlineMd text={question.q} />
      </h3>

      <ul className="mt-5 space-y-2.5" role="list">
        {item.order.map((original, pos) => {
          const verdict = reveal ? (pos === correct ? "ok" : pos === chosen ? "bad" : undefined) : undefined;
          const mark = verdict === "ok" ? "✓" : verdict === "bad" ? "✗" : "";
          return (
            <li key={original}>
              <button
                type="button"
                className="choice"
                aria-pressed={chosen === pos}
                data-verdict={verdict}
                disabled={!onPick}
                onClick={() => onPick?.(pos)}
              >
                <span className="choice-key" aria-hidden="true">
                  {KEYS[pos]}
                </span>
                <span className={reveal && !verdict ? "text-ink-soft" : undefined}>
                  <InlineMd text={question.options[original]} />
                  {reveal && verdict === "ok" && <span className="sr-only"> (correct answer)</span>}
                  {reveal && verdict === "bad" && <span className="sr-only"> (your answer, wrong)</span>}
                </span>
                <span className="choice-mark" aria-hidden="true">
                  {mark}
                </span>
              </button>
            </li>
          );
        })}
      </ul>

      {reveal && (
        <div className="mt-4 border-l-2 border-rule pl-4" role="status">
          <p className="text-sm font-semibold">
            {chosen === null ? (
              <span className="text-ink-soft">Not answered</span>
            ) : chosen === correct ? (
              <span className="text-ok">✓ Correct</span>
            ) : (
              <span className="text-bad">✗ Not quite</span>
            )}
          </p>
          <p className="qa-answer mt-1 !pb-0">
            <InlineMd text={question.explain} />
          </p>
          {moduleTitle && (
            <p className="mt-2 text-sm">
              <Link href={`/algorithms/${item.slug}`} prefetch={true} className="font-semibold underline underline-offset-4">
                Review {moduleTitle}
              </Link>
            </p>
          )}
        </div>
      )}
    </section>
  );
}
