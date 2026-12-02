/**
 * Exam assembly and grading. Pure functions over the MCQ bank
 * (content/quizzes.generated.ts), so they are easy to test and safe to call anywhere.
 *
 * Randomness goes through createRng(seed). The UI takes the seed from Date.now()
 * inside a click handler, never during render, so server and client markup agree.
 */
import { createRng } from "@/lib/engine/random";
import type { Level, QuizQuestion } from "@/lib/content/types";

export type Bank = Record<string, QuizQuestion[]>;

export const LEVELS: readonly Level[] = ["basic", "intermediate", "advanced"];

export interface QuestionRef {
  slug: string;
  id: string;
}

/** One question as asked: `order[k]` is the original option index shown at position k. */
export interface ExamItem extends QuestionRef {
  order: number[];
}

export interface ExamSpec {
  slugs: string[];
  levels: readonly Level[];
  count: number;
  seed: number;
  /** Restrict to these questions (e.g. the ones missed last time). */
  only?: ReadonlySet<string>;
}

export const refKey = (r: QuestionRef) => `${r.slug}/${r.id}`;

export function lookup(bank: Bank, ref: QuestionRef): QuizQuestion | undefined {
  return bank[ref.slug]?.find((q) => q.id === ref.id);
}

function pool(bank: Bank, slug: string, levels: readonly Level[], only?: ReadonlySet<string>): QuizQuestion[] {
  return (bank[slug] ?? []).filter((q) => levels.includes(q.level) && (!only || only.has(refKey({ slug, id: q.id }))));
}

/** How many questions match the spec's filters (the most an exam can ask). */
export function available(bank: Bank, spec: Pick<ExamSpec, "slugs" | "levels" | "only">): number {
  return spec.slugs.reduce((n, slug) => n + pool(bank, slug, spec.levels, spec.only).length, 0);
}

/**
 * Draws up to `count` questions, round-robin across the selected modules so a mixed
 * exam covers every module evenly, then shuffles question order and option order.
 */
export function buildExam(bank: Bank, spec: ExamSpec): ExamItem[] {
  const rng = createRng(spec.seed);
  const pools = rng
    .shuffle(spec.slugs)
    .map((slug) => ({ slug, qs: rng.shuffle(pool(bank, slug, spec.levels, spec.only)) }))
    .filter((p) => p.qs.length > 0);

  const picked: QuestionRef[] = [];
  for (let round = 0; picked.length < spec.count; round++) {
    const live = pools.filter((p) => round < p.qs.length);
    if (live.length === 0) break;
    for (const p of live) {
      if (picked.length >= spec.count) break;
      picked.push({ slug: p.slug, id: p.qs[round].id });
    }
  }
  return withOrder(bank, rng.shuffle(picked), rng.state);
}

/** Re-asks the given questions with fresh question and option order. */
export function reshuffle(bank: Bank, refs: readonly QuestionRef[], seed: number): ExamItem[] {
  const rng = createRng(seed);
  return withOrder(bank, rng.shuffle(refs), rng.state);
}

function withOrder(bank: Bank, refs: readonly QuestionRef[], seed: number): ExamItem[] {
  const rng = createRng(seed);
  return refs.map((r) => {
    const n = lookup(bank, r)?.options.length ?? 0;
    return { slug: r.slug, id: r.id, order: rng.shuffle(Array.from({ length: n }, (_, i) => i)) };
  });
}

/** `chosen` is the displayed position (index into item.order), or null if unanswered. */
export function isCorrect(bank: Bank, item: ExamItem, chosen: number | null): boolean {
  const q = lookup(bank, item);
  return q !== undefined && chosen !== null && item.order[chosen] === q.answer;
}

/** Displayed position of the correct option. */
export function correctPosition(bank: Bank, item: ExamItem): number {
  const q = lookup(bank, item);
  return q ? item.order.indexOf(q.answer) : -1;
}

export interface Score {
  correct: number;
  total: number;
}

export interface Grade {
  total: Score;
  byLevel: Record<Level, Score>;
  bySlug: Record<string, Score>;
  /** Questions answered wrong or left blank, in exam order. */
  missed: ExamItem[];
}

export function grade(bank: Bank, items: readonly ExamItem[], responses: readonly (number | null)[]): Grade {
  const empty = (): Score => ({ correct: 0, total: 0 });
  const g: Grade = {
    total: empty(),
    byLevel: { basic: empty(), intermediate: empty(), advanced: empty() },
    bySlug: {},
    missed: [],
  };
  items.forEach((item, i) => {
    const q = lookup(bank, item);
    if (!q) return;
    const ok = isCorrect(bank, item, responses[i] ?? null);
    const slug = (g.bySlug[item.slug] ??= empty());
    for (const s of [g.total, g.byLevel[q.level], slug]) {
      s.total += 1;
      if (ok) s.correct += 1;
    }
    if (!ok) g.missed.push(item);
  });
  return g;
}

export const percent = (s: Score) => (s.total === 0 ? 0 : Math.round((100 * s.correct) / s.total));
