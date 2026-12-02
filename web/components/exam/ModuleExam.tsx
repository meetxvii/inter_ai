"use client";

import { useState } from "react";
import type { QuizQuestion } from "@/lib/content/types";
import { reshuffle, type QuestionRef } from "@/lib/exam/build";
import { ExamSession } from "./ExamSession";
import { ExamSetup, startExam, type StartedExam } from "./ExamSetup";
import { QuizScore } from "./QuizScore";

/** One module's quiz: setup → attempt → review, all client-side. */
export function ModuleExam({ slug, title, questions }: { slug: string; title: string; questions: QuizQuestion[] }) {
  const bank = { [slug]: questions };
  const [run, setRun] = useState<{ exam: StartedExam; key: number } | null>(null);

  const retry = (refs: QuestionRef[]) =>
    setRun((r) => r && { exam: startExam(reshuffle(bank, refs, Date.now() >>> 0), r.exam.mode, r.exam.deadline !== null), key: r.key + 1 });

  if (run) {
    return (
      <ExamSession key={run.key} bank={bank} exam={run.exam} titles={{ [slug]: title }} onRetry={retry} onNew={() => setRun(null)} />
    );
  }
  return (
    <div className="space-y-8">
      <QuizScore slug={slug} />
      <ExamSetup bank={bank} slugs={[slug]} presets={[5, 10]} onStart={(exam) => setRun({ exam, key: 0 })} />
    </div>
  );
}
