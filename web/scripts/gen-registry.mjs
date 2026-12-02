#!/usr/bin/env node
/**
 * Scans content/algorithms/<slug>/ and writes three files (run automatically by
 * `pnpm dev` / `pnpm build` / `pnpm typecheck`):
 *   content/registry.generated.ts     meta + lazy MDX loader + code file list (used everywhere)
 *   content/quizzes.generated.ts      slug → MCQ bank from each module's quiz.ts
 *   content/playgrounds.generated.ts  STATIC imports of playground client components,
 *                                     imported only by the algorithm page. (A lazy import()
 *                                     of a client component fails Next 16's dev validation.)
 *   content/explainers.generated.ts   STATIC imports of each explain.tsx's named exports (the
 *                                     mini-interactives used by explain.mdx), same reason.
 *   content/losses.generated.ts       slug → loss & metric guide from each module's losses.ts
 *   content/losslabs.generated.ts     STATIC imports of each losslab.tsx (loss comparison lab)
 */
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = join(dirname(fileURLToPath(import.meta.url)), "..");
const ALGOS = join(WEB, "content", "algorithms");
const OUT = join(WEB, "content", "registry.generated.ts");
const OUT_PLAYGROUNDS = join(WEB, "content", "playgrounds.generated.ts");
const OUT_QUIZZES = join(WEB, "content", "quizzes.generated.ts");
const OUT_EXPLAINERS = join(WEB, "content", "explainers.generated.ts");
const OUT_LOSSES = join(WEB, "content", "losses.generated.ts");
const OUT_LOSSLABS = join(WEB, "content", "losslabs.generated.ts");

const CODE_ORDER = ["scratch.py", "library.py"];
const slugs = existsSync(ALGOS)
  ? readdirSync(ALGOS).filter((d) => statSync(join(ALGOS, d)).isDirectory()).sort()
  : [];

const problems = [];
const entries = [];
const imports = [];
const pgImports = [];
const pgEntries = [];
const qzImports = [];
const qzEntries = [];
const exImports = [];
const exEntries = [];
const lsImports = [];
const lsEntries = [];
const llImports = [];
const llEntries = [];

slugs.forEach((slug, i) => {
  const dir = join(ALGOS, slug);
  if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(slug)) problems.push(`${slug}: slug must be kebab-case`);
  for (const required of ["brief.md", "meta.ts", "index.mdx", "quiz.ts"]) {
    if (!existsSync(join(dir, required))) problems.push(`${slug}: missing ${required}`);
  }
  if (!existsSync(join(dir, "meta.ts"))) return;
  const metaSrc = readFileSync(join(dir, "meta.ts"), "utf8");
  if (!metaSrc.includes(`slug: "${slug}"`)) problems.push(`${slug}: meta.ts slug must be "${slug}"`);

  const codeDir = join(dir, "code");
  const codeFiles = existsSync(codeDir)
    ? readdirSync(codeDir)
        .filter((f) => f.endsWith(".py"))
        .sort((a, b) => {
          const ia = CODE_ORDER.indexOf(a), ib = CODE_ORDER.indexOf(b);
          return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
        })
    : [];

  const id = `m${i}`;
  imports.push(`import ${id} from "./algorithms/${slug}/meta";`);
  const lines = [
    `    meta: ${id},`,
    `    codeFiles: ${JSON.stringify(codeFiles)},`,
    `    loadContent: () => import("./algorithms/${slug}/index.mdx"),`,
  ];
  if (existsSync(join(dir, "explain.mdx"))) {
    lines.push(`    loadExplain: () => import("./algorithms/${slug}/explain.mdx"),`);
  }
  if (existsSync(join(dir, "explain.tsx"))) {
    // Named exports only: a client module's exports can't be enumerated from the server.
    const src = readFileSync(join(dir, "explain.tsx"), "utf8");
    const names = [...src.matchAll(/^export (?:function|const) ([A-Z][A-Za-z0-9]*)/gm)].map((m) => m[1]);
    if (!names.length) problems.push(`${slug}: explain.tsx exports no components`);
    exImports.push(`import { ${names.map((n) => `${n} as e${i}_${n}`).join(", ")} } from "./algorithms/${slug}/explain";`);
    exEntries.push(`  ${JSON.stringify(slug)}: { ${names.map((n) => `${n}: e${i}_${n}`).join(", ")} },`);
  }
  const hasPlayground = existsSync(join(dir, "playground.tsx"));
  lines.push(`    hasPlayground: ${hasPlayground},`);
  if (hasPlayground) {
    pgImports.push(`import p${i} from "./algorithms/${slug}/playground";`);
    pgEntries.push(`  ${JSON.stringify(slug)}: p${i},`);
  }
  const hasQuiz = existsSync(join(dir, "quiz.ts"));
  lines.push(`    hasQuiz: ${hasQuiz},`);
  if (hasQuiz) {
    qzImports.push(`import q${i} from "./algorithms/${slug}/quiz";`);
    qzEntries.push(`  ${JSON.stringify(slug)}: q${i},`);
  }
  const hasLosses = existsSync(join(dir, "losses.ts"));
  lines.push(`    hasLosses: ${hasLosses},`);
  if (hasLosses) {
    lsImports.push(`import l${i} from "./algorithms/${slug}/losses";`);
    lsEntries.push(`  ${JSON.stringify(slug)}: l${i},`);
  }
  if (existsSync(join(dir, "losslab.tsx"))) {
    if (!hasLosses) problems.push(`${slug}: losslab.tsx without losses.ts`);
    llImports.push(`import ll${i} from "./algorithms/${slug}/losslab";`);
    llEntries.push(`  ${JSON.stringify(slug)}: ll${i},`);
  }
  entries.push(`  {\n${lines.join("\n")}\n  },`);
});

if (problems.length) {
  console.error("gen-registry: content problems:\n  " + problems.join("\n  "));
  process.exit(1);
}

const source = `// AUTO-GENERATED by scripts/gen-registry.mjs. Do not edit; run \`pnpm gen:registry\`.
import type { ModuleEntry } from "@/lib/content/types";
${imports.join("\n")}

export const modules: ModuleEntry[] = [
${entries.join("\n")}
];
`;

const playgroundsSource = `// AUTO-GENERATED by scripts/gen-registry.mjs. Do not edit; run \`pnpm gen:registry\`.
// Imported only by app/algorithms/[slug]/page.tsx; each playground's JS loads only on its own page.
import type { ComponentType } from "react";
${pgImports.join("\n")}

export const playgrounds: Record<string, ComponentType> = {
${pgEntries.join("\n")}
};
`;

const quizzesSource = `// AUTO-GENERATED by scripts/gen-registry.mjs. Do not edit; run \`pnpm gen:registry\`.
// Plain data (no components): safe to import from server and client code.
import type { QuizQuestion } from "@/lib/content/types";
${qzImports.join("\n")}

export const quizzes: Record<string, QuizQuestion[]> = {
${qzEntries.join("\n")}
};
`;

const explainersSource = `// AUTO-GENERATED by scripts/gen-registry.mjs. Do not edit; run \`pnpm gen:registry\`.
// Mini-interactives for each explain.mdx. Imported only by app/algorithms/[slug]/page.tsx.
import type { ComponentType } from "react";
${exImports.join("\n")}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const explainers: Record<string, Record<string, ComponentType<any>>> = {
${exEntries.join("\n")}
};
`;

const lossesSource = `// AUTO-GENERATED by scripts/gen-registry.mjs. Do not edit; run \`pnpm gen:registry\`.
// Plain data (no components): safe to import from server and client code.
import type { LossGuide } from "@/lib/content/types";
${lsImports.join("\n")}

export const losses: Record<string, LossGuide> = {
${lsEntries.join("\n")}
};
`;

const lossLabsSource = `// AUTO-GENERATED by scripts/gen-registry.mjs. Do not edit; run \`pnpm gen:registry\`.
// Loss comparison labs (losslab.tsx). Imported only by app/algorithms/[slug]/page.tsx.
import type { ComponentType } from "react";
${llImports.join("\n")}

export const lossLabs: Record<string, ComponentType> = {
${llEntries.join("\n")}
};
`;

for (const [file, content] of [[OUT, source], [OUT_PLAYGROUNDS, playgroundsSource], [OUT_QUIZZES, quizzesSource], [OUT_EXPLAINERS, explainersSource], [OUT_LOSSES, lossesSource], [OUT_LOSSLABS, lossLabsSource]]) {
  const previous = existsSync(file) ? readFileSync(file, "utf8") : "";
  if (previous !== content) {
    writeFileSync(file, content);
    console.log(`gen-registry: ${slugs.length} module(s) → content/${file.split("/").pop()}`);
  }
}
