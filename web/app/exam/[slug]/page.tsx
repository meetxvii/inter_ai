import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import { notFound } from "next/navigation";
import { ModuleExam } from "@/components/exam/ModuleExam";
import { getModule, getModules, getQuiz } from "@/lib/content";
import { FAMILIES } from "@/lib/content/types";

export function generateStaticParams() {
  return getModules()
    .filter((m) => m.hasQuiz)
    .map((m) => ({ slug: m.meta.slug }));
}

export async function generateMetadata({ params }: PageProps<"/exam/[slug]">): Promise<Metadata> {
  const { slug } = await params;
  const mod = getModule(slug);
  return mod ? { title: `${mod.meta.title} quiz`, description: `Multiple-choice questions on ${mod.meta.title}.` } : {};
}

/** Same Suspense-around-params pattern as /algorithms/[slug] (see that page). */
export default function ModuleExamPage({ params }: PageProps<"/exam/[slug]">) {
  return (
    <Suspense fallback={<p className="frame pt-14 text-sm text-ink-faint">Loading quiz…</p>}>
      <ModuleExamContent params={params} />
    </Suspense>
  );
}

async function ModuleExamContent({ params }: Pick<PageProps<"/exam/[slug]">, "params">) {
  const { slug } = await params;
  const mod = getModule(slug);
  const questions = getQuiz(slug);
  if (!mod || questions.length === 0) notFound();
  const { meta } = mod;

  return (
    <div className="frame pb-24">
      <header className="pt-10 sm:pt-14">
        <nav aria-label="Breadcrumb" className="text-sm text-ink-faint">
          <Link href="/exam" className="hover:text-ink">
            Exam
          </Link>
          <span aria-hidden="true"> / </span>
          <span>{FAMILIES[meta.family].label}</span>
        </nav>
        <h1 className="algo-title mt-3">{meta.title} quiz</h1>
        <p className="mt-4 text-ink-soft">
          <span className="num">{questions.length}</span> multiple-choice questions.{" "}
          <Link href={`/algorithms/${slug}`} prefetch={true} className="font-semibold text-ink underline underline-offset-4">
            Read the {meta.title} page
          </Link>{" "}
          first if it’s new to you.
        </p>
      </header>
      <div className="mt-10">
        <ModuleExam slug={slug} title={meta.title} questions={questions} />
      </div>
    </div>
  );
}
