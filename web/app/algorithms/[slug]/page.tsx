import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import { notFound } from "next/navigation";
import { CheatSheet } from "@/components/algorithm/CheatSheet";
import { CodePanel } from "@/components/algorithm/CodePanel";
import { ExplainerVideos } from "@/components/algorithm/ExplainerVideos";
import { QuizScore } from "@/components/exam/QuizScore";
import { InterviewQA } from "@/components/algorithm/InterviewQA";
import { LossGuide } from "@/components/algorithm/LossGuide";
import { SlugLinks } from "@/components/algorithm/SlugLinks";
import { ReadingModes } from "@/components/explain/ReadingModes";
import { TutorDrawer } from "@/components/tutor/TutorDrawer";
import { explainers } from "@/content/explainers.generated";
import { lossLabs } from "@/content/losslabs.generated";
import { playgrounds } from "@/content/playgrounds.generated";
import { getLosses, getModule, getModules, getQuiz } from "@/lib/content";
import { FAMILIES } from "@/lib/content/types";

export function generateStaticParams() {
  return getModules().map((m) => ({ slug: m.meta.slug }));
}

export async function generateMetadata({ params }: PageProps<"/algorithms/[slug]">): Promise<Metadata> {
  const { slug } = await params;
  const mod = getModule(slug);
  return mod ? { title: mod.meta.title, description: mod.meta.summary } : {};
}

/**
 * The one template every algorithm uses. Order (see docs/ARCHITECTURE.md §6):
 * header → playground → [explainer · intuition · code | cheat sheet rail] → losses & metrics (lab + cards)
 * → interview Q&A → quiz link → related, plus the AI tutor drawer (components/tutor/)
 *
 * `params` is read inside <Suspense> (Next 16 + Partial Prefetching): the route gets one
 * URL-independent shell that navigates instantly, and each slug's content is prerendered.
 */
export default function AlgorithmPage({ params }: PageProps<"/algorithms/[slug]">) {
  return (
    <Suspense fallback={<AlgorithmFallback />}>
      <Algorithm params={params} />
    </Suspense>
  );
}

function AlgorithmFallback() {
  return (
    <div className="frame pb-24 pt-10 sm:pt-14" aria-busy="true">
      <p className="text-sm text-ink-faint">Loading algorithm…</p>
    </div>
  );
}

async function Algorithm({ params }: Pick<PageProps<"/algorithms/[slug]">, "params">) {
  const { slug } = await params;
  const mod = getModule(slug);
  if (!mod) notFound();
  const { meta } = mod;

  const { default: Content } = await mod.loadContent();
  const Explain = mod.loadExplain ? (await mod.loadExplain()).default : null;
  const Playground = playgrounds[slug] ?? null;
  const quizSize = getQuiz(slug).length;
  const lossGuide = getLosses(slug);

  return (
    <article className="frame pb-24">
      <header className="pt-10 sm:pt-14">
        <nav aria-label="Breadcrumb" className="text-sm text-ink-faint">
          <Link href="/" className="hover:text-ink">
            All algorithms
          </Link>
          <span aria-hidden="true"> / </span>
          <span>{FAMILIES[meta.family].label}</span>
        </nav>
        <h1 className="algo-title mt-3">{meta.title}</h1>
        <p className="algo-summary mt-4">{meta.summary}</p>
        {meta.prereqs.length > 0 && (
          <p className="mt-4 text-sm text-ink-soft">
            <span className="text-ink-faint">Builds on </span>
            <SlugLinks slugs={meta.prereqs} />
          </p>
        )}
      </header>

      {Playground && (
        <section aria-label="Playground" className="mt-10" data-tutor-region="Playground" data-tutor-section="Playground">
          <Playground />
        </section>
      )}

      <div className="reading-grid mt-16">
        <div className="min-w-0 space-y-16">
          {meta.scenes.length > 0 && (
            <section aria-labelledby="explainer-title" data-tutor-section="Explainer videos">
              <h2 id="explainer-title" className="section-title mb-5">
                Explainer
              </h2>
              <ExplainerVideos slug={slug} scenes={meta.scenes} />
            </section>
          )}

          <section aria-labelledby="intuition-title" data-tutor-section="Intuition">
            <h2 id="intuition-title" className="section-title mb-5">
              Intuition
            </h2>
            {Explain ? (
              <ReadingModes
                simple={
                  <div className="prose-ai">
                    <Explain components={explainers[slug] ?? {}} />
                  </div>
                }
                practitioner={
                  <div className="prose-ai">
                    <Content />
                  </div>
                }
              />
            ) : (
              <div className="prose-ai">
                <Content />
              </div>
            )}
          </section>

          {mod.codeFiles.length > 0 && (
            <section aria-labelledby="code-title" data-tutor-section="Code">
              <h2 id="code-title" className="section-title mb-5">
                Code
              </h2>
              <CodePanel slug={slug} files={mod.codeFiles} />
            </section>
          )}
        </div>

        <div className="margin-rail" data-tutor-section="Cheat sheet">
          <CheatSheet data={meta.cheatsheet} />
        </div>
      </div>

      {lossGuide && <LossGuide guide={lossGuide} Lab={lossLabs[slug] ?? null} />}

      {meta.interview.length > 0 && (
        <section aria-labelledby="interview-title" className="mt-20" data-tutor-section="Interview questions">
          <h2 id="interview-title" className="section-title mb-3">
            Interview questions
          </h2>
          <InterviewQA items={meta.interview} />
        </section>
      )}

      {quizSize > 0 && (
        <section aria-labelledby="quiz-title" className="mt-12 flex flex-wrap items-center gap-x-6 gap-y-3 border-y border-rule py-5">
          <div className="min-w-0 flex-1">
            <h2 id="quiz-title" className="text-lg font-bold">
              Test yourself
            </h2>
            <p className="mt-0.5 text-sm text-ink-soft">
              <span className="num">{quizSize}</span> multiple-choice questions, practice or exam mode.{" "}
              <QuizScore slug={slug} compact />
            </p>
          </div>
          <Link href={`/exam/${slug}`} prefetch={true} className="btn btn-primary h-11 px-5 text-base">
            Take the quiz
          </Link>
        </section>
      )}

      {meta.related.length > 0 && (
        <p className="mt-12 text-ink-soft">
          <span className="text-ink-faint">Related: </span>
          <SlugLinks slugs={meta.related} />
        </p>
      )}

      <TutorDrawer slug={slug} title={meta.title} />
    </article>
  );
}
