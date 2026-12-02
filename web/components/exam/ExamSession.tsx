"use client";

import Link from "next/link";
import { useEffect, useEffectEvent, useRef, useState } from "react";
import { grade, isCorrect, LEVELS, lookup, percent, type Bank, type Grade, type QuestionRef } from "@/lib/exam/build";
import { recordAttempt } from "@/lib/exam/storage";
import type { StartedExam } from "./ExamSetup";
import { LEVEL_LABEL, QuestionCard } from "./QuestionCard";

/**
 * Runs one attempt, then shows the review. Practice mode locks each answer and reveals it
 * immediately; exam mode lets you move freely and reveals everything on submit (or when
 * the timer runs out). Keys: 1–4 pick, Enter / → next, ← previous (keys never submit an exam).
 */
export function ExamSession({
  bank,
  exam,
  titles,
  onRetry,
  onNew,
}: {
  bank: Bank;
  exam: StartedExam;
  /** slug → module title; shown per question when the exam spans several modules. */
  titles: Record<string, string>;
  onRetry: (refs: QuestionRef[]) => void;
  onNew: () => void;
}) {
  const { items, mode, deadline, startedAt } = exam;
  const [responses, setResponses] = useState<(number | null)[]>(() => items.map(() => null));
  const [cursor, setCursor] = useState(0);
  const [result, setResult] = useState<{ grade: Grade; endedAt: number } | null>(null);
  const [now, setNow] = useState(startedAt);
  const topRef = useRef<HTMLDivElement>(null);

  const practice = mode === "practice";
  const mixed = new Set(items.map((i) => i.slug)).size > 1;
  const answered = responses.filter((r) => r !== null).length;
  const item = items[cursor];
  const question = lookup(bank, item);
  const locked = practice && responses[cursor] !== null;
  const last = cursor === items.length - 1;

  const finish = () => {
    if (result) return;
    const g = grade(bank, items, responses);
    recordAttempt(items, g, mode);
    // A late timer tick must not report more time than was allowed.
    setResult({ grade: g, endedAt: deadline === null ? Date.now() : Math.min(Date.now(), deadline) });
    topRef.current?.scrollIntoView({ block: "start" });
  };

  // Countdown (exam mode with timer). Runs out → submit.
  const onTick = useEffectEvent(() => {
    const t = Date.now();
    setNow(t);
    if (deadline !== null && t >= deadline) finish();
  });
  useEffect(() => {
    if (deadline === null || result) return;
    const id = window.setInterval(() => onTick(), 250);
    return () => window.clearInterval(id);
  }, [deadline, result]);

  const pick = (pos: number) => {
    if (result || locked) return;
    setResponses((rs) => rs.map((r, i) => (i === cursor ? pos : r)));
  };
  const go = (to: number) => setCursor(Math.max(0, Math.min(items.length - 1, to)));
  const next = () => (last ? finish() : go(cursor + 1));
  const canNext = !practice || locked;

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (result || e.metaKey || e.ctrlKey || e.altKey) return;
    const target = e.target as HTMLElement | null;
    if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) return;
    const n = Number(e.key);
    if (Number.isInteger(n) && n >= 1 && n <= item.order.length) {
      e.preventDefault();
      pick(n - 1);
    } else if ((e.key === "Enter" || e.key === "ArrowRight") && canNext && (practice || !last)) {
      // Keys never submit an exam (that's an explicit click). Enter on a focused button already clicks it.
      if (e.key === "Enter" && target?.tagName === "BUTTON") return;
      e.preventDefault();
      next();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      go(cursor - 1);
    }
  });
  useEffect(() => {
    const handler = (e: KeyboardEvent) => onKey(e);
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  if (result) {
    return (
      <div ref={topRef} className="scroll-mt-20">
        <Review
          bank={bank}
          exam={exam}
          responses={responses}
          result={result}
          titles={titles}
          mixed={mixed}
          onRetry={() => onRetry(result.grade.missed)}
          onNew={onNew}
        />
      </div>
    );
  }

  const remaining = deadline === null ? null : Math.max(0, Math.ceil((deadline - now) / 1000));

  return (
    <div ref={topRef} className="scroll-mt-20">
      <div className="flex flex-wrap items-center justify-between gap-3 text-sm">
        <span className="font-semibold">{practice ? "Practice" : "Exam"}</span>
        <span className="num text-ink-soft">
          {answered} of {items.length} answered
          {remaining !== null && (
            <>
              <span aria-hidden="true"> · </span>
              <span className={remaining <= 30 ? "font-semibold text-bad" : undefined} role="timer" aria-live="off">
                {formatClock(remaining)} left
              </span>
            </>
          )}
        </span>
      </div>
      <div className="progress-track mt-2" aria-hidden="true">
        <div className="progress-fill" style={{ width: `${(100 * (practice ? answered : cursor + 1)) / items.length}%` }} />
      </div>

      {!practice && (
        <nav aria-label="Questions" className="mt-4 flex flex-wrap gap-1.5">
          {items.map((it, i) => (
            <button
              key={`${it.slug}/${it.id}`}
              type="button"
              className={`btn num !h-8 !min-w-8 !px-0 text-xs ${responses[i] !== null ? "!bg-rule" : "text-ink-faint"}`}
              aria-current={i === cursor ? "step" : undefined}
              style={i === cursor ? { boxShadow: "inset 0 0 0 1px var(--ink)", borderColor: "var(--ink)" } : undefined}
              onClick={() => go(i)}
              aria-label={`Question ${i + 1}${responses[i] !== null ? ", answered" : ""}`}
            >
              {i + 1}
            </button>
          ))}
        </nav>
      )}

      <div className="mt-8 max-w-3xl">
        {question && (
          <QuestionCard
            key={`${item.slug}/${item.id}`}
            question={question}
            item={item}
            chosen={responses[cursor]}
            reveal={locked}
            onPick={locked ? undefined : pick}
            number={cursor + 1}
            total={items.length}
            moduleTitle={mixed ? titles[item.slug] : undefined}
          />
        )}

        <div className="mt-8 flex flex-wrap items-center gap-3">
          <button type="button" className="btn" onClick={() => go(cursor - 1)} disabled={cursor === 0}>
            ← Previous
          </button>
          <button type="button" className="btn btn-primary" onClick={next} disabled={!canNext}>
            {last ? (practice ? "See results" : "Submit") : "Next →"}
          </button>
          {!practice && !last && (
            <button type="button" className="btn" onClick={finish}>
              Submit now{answered < items.length ? ` (${items.length - answered} unanswered)` : ""}
            </button>
          )}
          <span className="hidden text-xs text-ink-faint sm:inline">Keys: 1–4 to answer, Enter for next</span>
        </div>
      </div>
    </div>
  );
}

function Review({
  bank,
  exam,
  responses,
  result,
  titles,
  mixed,
  onRetry,
  onNew,
}: {
  bank: Bank;
  exam: StartedExam;
  responses: (number | null)[];
  result: { grade: Grade; endedAt: number };
  titles: Record<string, string>;
  mixed: boolean;
  onRetry: () => void;
  onNew: () => void;
}) {
  const [filter, setFilter] = useState<"all" | "missed">("all");
  const g = result.grade;
  const pct = percent(g.total);
  const elapsed = Math.round((result.endedAt - exam.startedAt) / 1000);
  const timedOut = exam.deadline !== null && result.endedAt >= exam.deadline;
  const shown = exam.items.map((item, i) => ({ item, i })).filter(({ item, i }) => filter === "all" || !isCorrect(bank, item, responses[i]));
  const modules = Object.entries(g.bySlug).sort(([, a], [, b]) => percent(a) - percent(b));

  return (
    <div>
      <p className="text-sm font-semibold text-ink-soft">
        {exam.mode === "practice" ? "Practice" : "Exam"} results{timedOut && " · time ran out"}
      </p>
      <p className="mt-2 flex flex-wrap items-baseline gap-x-4">
        <span className="text-5xl font-bold num">{pct}%</span>
        <span className="text-lg text-ink-soft">
          {g.total.correct} of {g.total.total} correct · {formatClock(elapsed)}
        </span>
      </p>

      <dl className="mt-6 grid max-w-lg grid-cols-3 gap-3">
        {LEVELS.filter((l) => g.byLevel[l].total > 0).map((l) => (
          <div key={l}>
            <dt className="text-xs text-ink-faint">{LEVEL_LABEL[l]}</dt>
            <dd className="text-lg font-semibold num">
              {g.byLevel[l].correct}/{g.byLevel[l].total}
            </dd>
          </div>
        ))}
      </dl>

      {mixed && (
        <table className="mt-8 w-full max-w-xl text-sm">
          <caption className="field-label mb-2 text-left">By module, weakest first</caption>
          <tbody>
            {modules.map(([slug, s]) => (
              <tr key={slug} className="border-t border-rule">
                <td className="py-2 pr-4">
                  <Link href={`/algorithms/${slug}`} prefetch={true} className="font-semibold hover:underline">
                    {titles[slug] ?? slug}
                  </Link>
                </td>
                <td className="py-2 text-right num text-ink-soft">
                  {s.correct}/{s.total}
                </td>
                <td className="w-16 py-2 text-right num font-semibold">{percent(s)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <div className="mt-8 flex flex-wrap gap-3">
        {g.missed.length > 0 && (
          <button type="button" className="btn btn-primary" onClick={onRetry}>
            Retry the {g.missed.length} missed
          </button>
        )}
        <button type="button" className={g.missed.length > 0 ? "btn" : "btn btn-primary"} onClick={onNew}>
          New attempt
        </button>
      </div>

      <div className="mt-14 flex flex-wrap items-center justify-between gap-3 border-b border-rule pb-3">
        <h3 className="section-title">Review</h3>
        <div className="segmented" role="group" aria-label="Show">
          <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>
            All {exam.items.length}
          </button>
          <button type="button" aria-pressed={filter === "missed"} onClick={() => setFilter("missed")} disabled={g.missed.length === 0}>
            Missed {g.missed.length}
          </button>
        </div>
      </div>
      <ol className="max-w-3xl">
        {shown.map(({ item, i }) => {
          const q = lookup(bank, item);
          return q ? (
            <li key={`${item.slug}/${item.id}`} className="border-b border-rule py-8">
              <QuestionCard
                question={q}
                item={item}
                chosen={responses[i]}
                reveal
                number={i + 1}
                total={exam.items.length}
                moduleTitle={mixed ? titles[item.slug] : undefined}
              />
            </li>
          ) : null;
        })}
      </ol>
    </div>
  );
}

function formatClock(seconds: number) {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}
