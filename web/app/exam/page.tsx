import type { Metadata } from "next";
import { ExamBuilder, type ExamFamily } from "@/components/exam/ExamBuilder";
import { getCatalog, getQuizBank } from "@/lib/content";

export const metadata: Metadata = {
  title: "Exam",
  description: "Multiple-choice exams across any mix of AI algorithms, in practice or timed exam mode.",
};

export default function ExamPage() {
  const bank = getQuizBank();
  const families: ExamFamily[] = getCatalog()
    .map((f) => ({
      family: f.family,
      label: f.label,
      modules: f.items.filter((i) => bank[i.slug]?.length).map((i) => ({ slug: i.slug, title: i.title, count: bank[i.slug].length })),
    }))
    .filter((f) => f.modules.length > 0);
  const total = families.reduce((n, f) => n + f.modules.reduce((m, x) => m + x.count, 0), 0);

  return (
    <div className="frame pb-24 pt-14 sm:pt-20">
      <h1 className="algo-title max-w-[18ch]">Test yourself</h1>
      <p className="algo-summary mt-5">
        Multiple-choice questions on every algorithm. Practise with instant explanations, or sit a timed exam and review
        it at the end. Each algorithm page also has its own quiz.
      </p>
      <p className="mt-3 text-sm text-ink-faint">
        {total} questions across {families.reduce((n, f) => n + f.modules.length, 0)} algorithms. Results stay in this
        browser.
      </p>
      <div className="mt-12">
        <ExamBuilder bank={bank} families={families} />
      </div>
    </div>
  );
}
