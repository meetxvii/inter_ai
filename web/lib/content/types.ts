/**
 * Content model for algorithm modules. Each module's meta.ts default-exports
 * `defineAlgorithm({...})`. Structured data (cheat sheet, interview Q&A) lives
 * here, not in MDX, because the knowledge map, compare mode, flashcards and the
 * AI tutor all read it.
 *
 * Inline strings support a markdown subset: `code`, **bold**, $math$.
 */

export const FAMILIES = {
  "classic-ml": { label: "Classic ML", order: 1 },
  "nn-fundamentals": { label: "Neural Net Fundamentals", order: 2 },
  "deep-architectures": { label: "Deep Architectures", order: 3 },
  "generative-rl-search": { label: "Generative · RL · Search", order: 4 },
  "llms-agents": { label: "LLMs & Agents", order: 5 },
} as const;

export type Family = keyof typeof FAMILIES;

/** What kind of problem a playground solves. Compare mode pairs modules with the same task. */
export type Task =
  | "classification-2d"
  | "regression-1d"
  | "clustering-2d"
  | "dim-reduction"
  | "sequence"
  | "image"
  | "generation"
  | "rl-gridworld"
  | "search-graph"
  | "game-tree"
  | "concept";

/** live = TS implementation in algo.ts; trace = replay of offline PyTorch run; none = no playground. */
export type Compute = "live" | "trace" | "none";

/** planned = roadmap only; rough = M1 breadth pass; polished = M3+. */
export type Status = "planned" | "rough" | "polished";

export type Level = "basic" | "intermediate" | "advanced";

export interface InterviewQA {
  q: string;
  a: string;
  level: Level;
}

export interface CheatSheet {
  time: { train: string; predict: string };
  space: string;
  /** Key equations ($math$). The page keeps prose light; formulas live here. */
  equations?: string[];
  hyperparams: { name: string; effect: string }[];
  assumptions: string[];
  failureModes: string[];
  useWhen: string[];
  avoidWhen: string[];
}

export interface SceneRef {
  /** Manim Scene class name in scene.py → /media/<slug>/<id>.mp4 */
  id: string;
  title: string;
}

export interface AlgorithmMeta {
  slug: string;
  title: string;
  family: Family;
  /** One sentence a practitioner would say in an interview. */
  summary: string;
  tags: string[];
  /** Slugs (may be roadmap-only). */
  prereqs: string[];
  related: string[];
  task: Task;
  compute: Compute;
  status: Exclude<Status, "planned">;
  scenes: SceneRef[];
  cheatsheet: CheatSheet;
  interview: InterviewQA[];
}

export function defineAlgorithm(meta: AlgorithmMeta): AlgorithmMeta {
  return meta;
}

/**
 * One multiple-choice question in a module's quiz.ts. `type` is the discriminant so
 * other formats (multi-select, numeric, ordering) can join the QuizQuestion union later.
 * Options are shuffled at display time, so never write "all/none of the above".
 */
export interface McqQuestion {
  type: "mcq";
  /** kebab-case, unique within the module; the stable key for saved results. */
  id: string;
  level: Level;
  /** Inline markdown subset: `code`, **bold**, $math$. */
  q: string;
  /** Exactly 4 distinct options. */
  options: string[];
  /** Index into `options` as written. */
  answer: number;
  /** 1–2 sentences: why the answer is right, or the trap in the distractors. */
  explain: string;
}

export type QuizQuestion = McqQuestion;

export function defineQuiz(questions: QuizQuestion[]): QuizQuestion[] {
  return questions;
}

/**
 * One loss function, training criterion or evaluation metric in a module's losses.ts.
 * Inline markdown subset everywhere (`code`, **bold**, $math$).
 */
export interface LossEntry {
  /** kebab-case, unique within the module. */
  id: string;
  name: string;
  /** One formula; usually a single $…$ span. */
  formula: string;
  /** 1–3 sentences: what it measures and how it behaves. */
  what: string;
  pros: string[];
  cons: string[];
  /** Short "reach for it when…" line. */
  useWhen?: string;
  /** The algorithm's standard choice in this group. */
  standard?: boolean;
}

export interface LossGroup {
  /** e.g. "Training losses", "Split criteria", "Evaluation metrics". */
  title: string;
  /** Whether entries are optimised during training or only used to evaluate/choose. */
  kind: "objective" | "metric";
  blurb?: string;
  entries: LossEntry[];
}

/**
 * The "Loss functions & metrics" section of a module (losses.ts). The interactive comparison
 * lives in losslab.tsx (default export, 'use client'), statically imported via content/losslabs.generated.ts.
 */
export interface LossGuide {
  /** 1–2 sentences: what "loss" means for this algorithm. */
  intro: string;
  groups: LossGroup[];
  /** The lab's one-line "Try this" prompt. */
  tryThis?: string;
}

export function defineLosses(guide: LossGuide): LossGuide {
  return guide;
}

export interface RoadmapEntry {
  slug: string;
  title: string;
  family: Family;
}

/** Shape of each entry in content/registry.generated.ts. */
export interface ModuleEntry {
  meta: AlgorithmMeta;
  /** Files in code/, ordered: scratch.py, library.py, then alphabetical. */
  codeFiles: string[];
  loadContent: () => Promise<{ default: React.ComponentType }>;
  /**
   * Optional plain-language explainer (`explain.mdx`), shown as the "Explained simply" reading mode.
   * Its mini-interactives come from `explain.tsx` via content/explainers.generated.ts and are passed in as `components`.
   */
  loadExplain?: () => Promise<{ default: import("mdx/types").MDXContent }>;
  /** Component lives in content/playgrounds.generated.ts (static import; see gen-registry.mjs). */
  hasPlayground: boolean;
  /** Question bank lives in content/quizzes.generated.ts. */
  hasQuiz: boolean;
  /** losses.ts data lives in content/losses.generated.ts; the lab in content/losslabs.generated.ts. */
  hasLosses: boolean;
}
