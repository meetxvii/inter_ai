import { losses } from "@/content/losses.generated";
import { quizzes } from "@/content/quizzes.generated";
import { modules } from "@/content/registry.generated";
import { roadmap } from "@/content/roadmap";
import { FAMILIES, type Family, type LossGuide, type ModuleEntry, type QuizQuestion, type Status } from "./types";

export function getModules(): ModuleEntry[] {
  return modules;
}

export function getModule(slug: string): ModuleEntry | undefined {
  return modules.find((m) => m.meta.slug === slug);
}

export interface SlugRef {
  slug: string;
  title: string;
  /** false → roadmap-only (planned) or unknown */
  available: boolean;
}

/** Resolve a prereq/related slug to a display title, whether implemented or only planned. */
export function resolveSlug(slug: string): SlugRef {
  const mod = getModule(slug);
  if (mod) return { slug, title: mod.meta.title, available: true };
  const planned = roadmap.find((r) => r.slug === slug);
  return { slug, title: planned?.title ?? slug, available: false };
}

export interface CatalogItem {
  slug: string;
  title: string;
  family: Family;
  status: Status;
  summary?: string;
  tags: string[];
}

/** Roadmap order, with implemented modules merged in (plus any module not on the roadmap). */
export function getCatalog(): { family: Family; label: string; items: CatalogItem[] }[] {
  const seen = new Set<string>();
  const items: CatalogItem[] = roadmap.map((r) => {
    seen.add(r.slug);
    const mod = getModule(r.slug);
    return mod
      ? { slug: r.slug, title: mod.meta.title, family: mod.meta.family, status: mod.meta.status, summary: mod.meta.summary, tags: mod.meta.tags }
      : { slug: r.slug, title: r.title, family: r.family, status: "planned", tags: [] };
  });
  for (const m of modules) {
    if (!seen.has(m.meta.slug)) {
      items.push({ slug: m.meta.slug, title: m.meta.title, family: m.meta.family, status: m.meta.status, summary: m.meta.summary, tags: m.meta.tags });
    }
  }
  return (Object.keys(FAMILIES) as Family[])
    .sort((a, b) => FAMILIES[a].order - FAMILIES[b].order)
    .map((family) => ({ family, label: FAMILIES[family].label, items: items.filter((i) => i.family === family) }));
}

export function getQuiz(slug: string): QuizQuestion[] {
  return quizzes[slug] ?? [];
}

/** Every module's MCQ bank, keyed by slug. */
export function getQuizBank(): Record<string, QuizQuestion[]> {
  return quizzes;
}

export function getLosses(slug: string): LossGuide | undefined {
  return losses[slug];
}

/** Every module's loss & metric guide, keyed by slug. */
export function getLossBank(): Record<string, LossGuide> {
  return losses;
}
