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
  /** Component lives in content/playgrounds.generated.ts (static import; see gen-registry.mjs). */
  hasPlayground: boolean;
}
