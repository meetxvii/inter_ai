"use client";

import Link from "next/link";
import { useState } from "react";
import { reshuffle, type Bank, type QuestionRef } from "@/lib/exam/build";
import { useExamStore } from "@/lib/exam/storage";
import { ExamSession } from "./ExamSession";
import { ExamSetup, startExam, type StartedExam } from "./ExamSetup";

export interface ExamFamily {
  family: string;
  label: string;
  modules: { slug: string; title: string; count: number }[];
}

/** Mixed exam: pick modules (by family), then the same setup → attempt → review flow. */
export function ExamBuilder({ bank, families }: { bank: Bank; families: ExamFamily[] }) {
  const allSlugs = families.flatMap((f) => f.modules.map((m) => m.slug));
  const titles = Object.fromEntries(families.flatMap((f) => f.modules.map((m) => [m.slug, m.title])));
  const [selected, setSelected] = useState<ReadonlySet<string>>(() => new Set(allSlugs));
  const [run, setRun] = useState<{ exam: StartedExam; key: number } | null>(null);

  const slugs = allSlugs.filter((s) => selected.has(s));
  const toggle = (slug: string) =>
    setSelected((sel) => {
      const next = new Set(sel);
      if (!next.delete(slug)) next.add(slug);
      return next;
    });
  const setFamily = (family: ExamFamily, on: boolean) =>
    setSelected((sel) => {
      const next = new Set(sel);
      for (const m of family.modules) {
        if (on) next.add(m.slug);
        else next.delete(m.slug);
      }
      return next;
    });

  const retry = (refs: QuestionRef[]) =>
    setRun((r) => r && { exam: startExam(reshuffle(bank, refs, Date.now() >>> 0), r.exam.mode, r.exam.deadline !== null), key: r.key + 1 });

  if (run) {
    return <ExamSession key={run.key} bank={bank} exam={run.exam} titles={titles} onRetry={retry} onNew={() => setRun(null)} />;
  }

  return (
    <div>
      <section aria-labelledby="modules-title">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <h2 id="modules-title" className="section-title">
            1. Pick modules
          </h2>
          <div className="flex gap-2">
            <button type="button" className="btn" onClick={() => setSelected(new Set(allSlugs))}>
              Select all
            </button>
            <button type="button" className="btn" onClick={() => setSelected(new Set())}>
              Clear
            </button>
          </div>
        </div>
        <div className="mt-6 grid gap-x-10 gap-y-10 sm:grid-cols-2 lg:grid-cols-4">
          {families.map((f) => {
            const on = f.modules.filter((m) => selected.has(m.slug)).length;
            return (
              <fieldset key={f.family}>
                <legend className="flex w-full items-baseline justify-between gap-2 border-b-2 border-ink pb-2">
                  <span className="text-base font-bold">{f.label}</span>
                  <button
                    type="button"
                    className="text-xs font-semibold text-ink-soft underline-offset-4 hover:underline"
                    onClick={() => setFamily(f, on < f.modules.length)}
                  >
                    {on < f.modules.length ? "All" : "None"}
                  </button>
                </legend>
                <ul className="mt-1">
                  {f.modules.map((m) => (
                    <li key={m.slug}>
                      <label className="flex cursor-pointer items-baseline gap-2.5 py-1.5">
                        <input
                          type="checkbox"
                          className="size-4 shrink-0 translate-y-[2px] accent-[var(--ink)]"
                          checked={selected.has(m.slug)}
                          onChange={() => toggle(m.slug)}
                        />
                        <span className={selected.has(m.slug) ? undefined : "text-ink-soft"}>{m.title}</span>
                        <span className="ml-auto text-xs text-ink-faint num">{m.count}</span>
                      </label>
                    </li>
                  ))}
                </ul>
              </fieldset>
            );
          })}
        </div>
      </section>

      <section aria-labelledby="setup-title" className="mt-14">
        <h2 id="setup-title" className="section-title mb-6">
          2. Set up the exam
        </h2>
        {slugs.length === 0 ? (
          <p className="text-ink-soft">Pick at least one module above.</p>
        ) : (
          <ExamSetup
            bank={bank}
            slugs={slugs}
            presets={[10, 20, 30, 50]}
            onStart={(exam) => setRun({ exam, key: 0 })}
            startLabel={`Start · ${slugs.length} module${slugs.length === 1 ? "" : "s"}`}
          />
        )}
      </section>

      <ExamHistory titles={titles} />
    </div>
  );
}

function ExamHistory({ titles }: { titles: Record<string, string> }) {
  const { history, modules } = useExamStore();
  const taken = Object.entries(modules).sort(([a], [b]) => (titles[a] ?? a).localeCompare(titles[b] ?? b));
  if (history.length === 0) return null;
  return (
    <section aria-labelledby="history-title" className="mt-16 grid gap-12 lg:grid-cols-2">
      <div>
        <h2 id="history-title" className="section-title mb-4">
          Recent attempts
        </h2>
        <table className="w-full text-sm">
          <tbody>
            {history.slice(0, 10).map((h) => (
              <tr key={h.at} className="border-t border-rule">
                <td className="py-2 pr-3 text-ink-faint num">{new Date(h.at).toLocaleDateString()}</td>
                <td className="py-2 pr-3">
                  {h.slugs.length === 1 ? (titles[h.slugs[0]] ?? h.slugs[0]) : `${h.slugs.length} modules`}
                  <span className="text-ink-faint"> · {h.mode}</span>
                </td>
                <td className="py-2 text-right font-semibold num">
                  {h.correct}/{h.total}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {taken.length > 0 && (
        <div>
          <h2 className="section-title mb-4">Module quizzes</h2>
          <table className="w-full text-sm">
            <tbody>
              {taken.map(([slug, r]) => (
                <tr key={slug} className="border-t border-rule">
                  <td className="py-2 pr-3">
                    <Link href={`/exam/${slug}`} prefetch={true} className="font-semibold hover:underline">
                      {titles[slug] ?? slug}
                    </Link>
                  </td>
                  <td className="py-2 pr-3 text-right text-ink-soft num">last {r.last}%</td>
                  <td className="py-2 text-right font-semibold num">best {r.best}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
