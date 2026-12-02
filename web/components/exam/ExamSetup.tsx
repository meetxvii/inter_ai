"use client";

import { useState } from "react";
import type { Level } from "@/lib/content/types";
import { available, buildExam, LEVELS, type Bank, type ExamItem } from "@/lib/exam/build";
import { missedKeys, useExamStore, type ExamMode } from "@/lib/exam/storage";
import { LEVEL_LABEL } from "./QuestionCard";

export const SECONDS_PER_QUESTION = 60;

export interface StartedExam {
  items: ExamItem[];
  mode: ExamMode;
  startedAt: number;
  /** null = untimed. */
  deadline: number | null;
}

/** Fixed timing for a new attempt. Called from click handlers only (reads the clock). */
export function startExam(items: ExamItem[], mode: ExamMode, timed: boolean): StartedExam {
  const startedAt = Date.now();
  return { items, mode, startedAt, deadline: timed ? startedAt + items.length * SECONDS_PER_QUESTION * 1000 : null };
}

/** Mode, length, levels, timer and "missed only" for an attempt over `slugs`. */
export function ExamSetup({
  bank,
  slugs,
  presets,
  onStart,
  startLabel = "Start",
}: {
  bank: Bank;
  slugs: string[];
  /** Suggested lengths; "All" is always offered. */
  presets: number[];
  onStart: (exam: StartedExam) => void;
  startLabel?: string;
}) {
  const store = useExamStore();
  const [mode, setMode] = useState<ExamMode>("practice");
  const [levels, setLevels] = useState<Level[]>([...LEVELS]);
  const [count, setCount] = useState<number>(presets[0]);
  const [timed, setTimed] = useState(false);
  const [missedOnly, setMissedOnly] = useState(false);

  const missed = missedKeys(store, slugs);
  const only = missedOnly && missed.size > 0 ? missed : undefined;
  const avail = available(bank, { slugs, levels, only });
  const lengths = [...new Set([...presets.filter((p) => p < avail), avail])].filter((n) => n > 0);
  const length = Math.min(count, avail);

  const toggleLevel = (level: Level) =>
    setLevels((ls) => (ls.includes(level) ? (ls.length > 1 ? ls.filter((l) => l !== level) : ls) : LEVELS.filter((l) => l === level || ls.includes(l))));

  const start = () => {
    const items = buildExam(bank, { slugs, levels, count: length, seed: Date.now() >>> 0, only });
    if (items.length > 0) onStart(startExam(items, mode, mode === "exam" && timed));
  };

  return (
    <div className="space-y-6">
      <fieldset>
        <legend className="field-label mb-1.5">Mode</legend>
        <div className="segmented" role="group">
          <button type="button" aria-pressed={mode === "practice"} onClick={() => setMode("practice")}>
            Practice
          </button>
          <button type="button" aria-pressed={mode === "exam"} onClick={() => setMode("exam")}>
            Exam
          </button>
        </div>
        <p className="mt-1.5 text-sm text-ink-soft">
          {mode === "practice"
            ? "See the answer and why right after each question."
            : "Answers stay hidden until you submit. Optional timer."}
        </p>
      </fieldset>

      <fieldset>
        <legend className="field-label mb-1.5">Levels</legend>
        <div className="segmented" role="group">
          {LEVELS.map((level) => (
            <button key={level} type="button" aria-pressed={levels.includes(level)} onClick={() => toggleLevel(level)}>
              {LEVEL_LABEL[level]}
            </button>
          ))}
        </div>
      </fieldset>

      <fieldset>
        <legend className="field-label mb-1.5">Questions</legend>
        <div className="segmented" role="group">
          {lengths.map((n) => (
            <button key={n} type="button" aria-pressed={length === n} onClick={() => setCount(n)} className="num">
              {n === avail ? `All ${n}` : n}
            </button>
          ))}
        </div>
      </fieldset>

      <div className="flex flex-wrap gap-x-6 gap-y-2">
        <label className={`flex min-h-9 items-center gap-2 text-sm font-semibold ${mode === "exam" ? "text-ink-soft" : "text-ink-faint"}`}>
          <input
            type="checkbox"
            className="size-4 accent-[var(--ink)]"
            checked={mode === "exam" && timed}
            disabled={mode !== "exam"}
            onChange={(e) => setTimed(e.target.checked)}
          />
          Timer: 1 min per question
        </label>
        <label className={`flex min-h-9 items-center gap-2 text-sm font-semibold ${missed.size > 0 ? "text-ink-soft" : "text-ink-faint"}`}>
          <input
            type="checkbox"
            className="size-4 accent-[var(--ink)]"
            checked={missedOnly && missed.size > 0}
            disabled={missed.size === 0}
            onChange={(e) => setMissedOnly(e.target.checked)}
          />
          <span>
            Only questions I missed last time <span className="num font-normal text-ink-faint">({missed.size})</span>
          </span>
        </label>
      </div>

      <div className="flex items-center gap-4">
        <button type="button" className="btn btn-primary h-11 px-5 text-base" onClick={start} disabled={length === 0}>
          {startLabel}
        </button>
        <span className="text-sm text-ink-faint num">
          {length === 0 ? "No questions match these filters" : `${length} question${length === 1 ? "" : "s"}`}
          {length > 0 && mode === "exam" && timed && ` · ${length} min`}
        </span>
      </div>
    </div>
  );
}
