#!/usr/bin/env node
/**
 * Scaffold a new algorithm module from templates.
 *
 *   pnpm new:algo knn                       # title/family taken from content/roadmap.ts
 *   pnpm new:algo my-algo --family classic-ml --title "My Algo" --compute live|trace|none
 *
 * Pairing rule (see CLAUDE.md): agree the design brief with the user before
 * filling in playground.tsx and scene.py.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const WEB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const slug = args.find((a) => !a.startsWith("--"));
const flag = (name) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : undefined;
};

if (!slug || !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(slug)) {
  console.error("usage: pnpm new:algo <kebab-slug> [--family f] [--title t] [--compute live|trace|none]");
  process.exit(1);
}

const roadmapSrc = readFileSync(join(WEB, "content", "roadmap.ts"), "utf8");
const line = roadmapSrc.split("\n").find((l) => l.includes(`slug: "${slug}"`));
const fromRoadmap = (key) => line?.match(new RegExp(`${key}: "([^"]+)"`))?.[1];

const title = flag("title") ?? fromRoadmap("title");
const family = flag("family") ?? fromRoadmap("family");
const compute = flag("compute") ?? "live";
if (!title || !family) {
  console.error(`"${slug}" is not in content/roadmap.ts; pass --title and --family (or add it to the roadmap).`);
  process.exit(1);
}
if (!["live", "trace", "none"].includes(compute)) {
  console.error("--compute must be live, trace or none");
  process.exit(1);
}

const dir = join(WEB, "content", "algorithms", slug);
if (existsSync(dir)) {
  console.error(`content/algorithms/${slug} already exists`);
  process.exit(1);
}

const pascal = slug.replace(/(^|-)([a-z0-9])/g, (_, __, c) => c.toUpperCase());

const files = {
  "brief.md": `# ${title}: design brief

Agreed with the user on YYYY-MM-DD, before building visuals (see CLAUDE.md, "pair on every algorithm").

- **Playground**: TODO (what it shows, what you can change)
- **Step granularity**: TODO
- **Controls**: TODO
- **Explainer video**: TODO (scenes and rough length)
- **Math depth**: TODO
- **Interview focus**: TODO
`,
  "meta.ts": `import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "${slug}",
  title: "${title}",
  family: "${family}",
  summary: "TODO: one sentence a practitioner would say in an interview.",
  tags: [],
  prereqs: [],
  related: [],
  task: "concept",
  compute: "${compute}",
  status: "rough",
  scenes: [],
  cheatsheet: {
    time: { train: "TODO", predict: "TODO" },
    space: "TODO",
    hyperparams: [],
    assumptions: [],
    failureModes: [],
    useWhen: [],
    avoidWhen: [],
  },
  interview: [],
});
`,
  "quiz.ts": `import { defineQuiz } from "@/lib/content/types";

// ~15 MCQs (≥3 per level), 4 distinct options each, no "all/none of the above"
// (options are shuffled). content/quizzes.test.ts enforces the rules.
export default defineQuiz([
  {
    type: "mcq",
    id: "todo",
    level: "basic",
    q: "TODO",
    options: ["TODO correct", "TODO distractor 1", "TODO distractor 2", "TODO distractor 3"],
    answer: 0,
    explain: "TODO",
  },
]);
`,
  "losses.ts": `import { defineLosses } from "@/lib/content/types";

// "Loss functions & metrics" section: ≥1 objective group and ≥1 metric group, ≥5 entries,
// each with formula, what, pros and cons. content/losses.test.ts enforces the rules.
export default defineLosses({
  intro: "TODO: what the loss is for this algorithm, in one or two sentences.",
  tryThis: "TODO: one concrete thing to try in the lab, checked against the lab's numbers.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      entries: [
        { id: "todo-loss", name: "TODO", formula: "$\\text{TODO}$", what: "TODO: what it measures and how it behaves.", pros: ["TODO"], cons: ["TODO"], standard: true },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        { id: "todo-metric", name: "TODO", formula: "$\\text{TODO}$", what: "TODO: what it measures and how it behaves.", pros: ["TODO"], cons: ["TODO"], standard: true },
      ],
    },
  ],
});
`,
  "losslab.tsx": `"use client";

import { LabFrame } from "@/components/losslab/common";

/**
 * Loss lab: the same algorithm under each loss in losses.ts, scored on every metric.
 * Reuse components/losslab (RegressionLossLab, MarginLossLab, SoftmaxLossLab, BinaryMetricsPanel, LossMatrix).
 */
export default function LossLab() {
  return (
    <LabFrame title="TODO" subtitle="TODO">
      <p className="text-sm text-ink-soft">TODO: loss comparison</p>
    </LabFrame>
  );
}
`,
  "index.mdx": `TODO: the intuition in a few short paragraphs, then the key equations.

$$
\\text{TODO}
$$
`,
  "code/scratch.py": `"""${title}, from scratch with NumPy."""

import numpy as np

rng = np.random.default_rng(0)
# TODO
print("${slug}: scratch implementation TODO")
`,
  "code/library.py": `"""${title} with scikit-learn / PyTorch."""

# TODO
print("${slug}: library example TODO")
`,
  "scene.py": `"""Manim scenes for ${title}. Render: cd python && uv run inter-ai-render ${slug} -q l"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import FadeIn, Scene, Text, Write


class ${pascal}Intro(Scene):
    def construct(self):
        style.apply(self)
        title = Text("${title}", font=style.FONT, color=style.FOREGROUND)
        self.play(Write(title))
        self.wait(0.5)
        self.play(FadeIn(Text("TODO: storyboard", font=style.FONT, color=style.MUTED).scale(0.6).next_to(title, direction=[0, -1, 0])))
`,
};

if (compute === "live") {
  files["algo.ts"] = `import type { StepAlgorithm } from "@/lib/engine/types";
import { createRng } from "@/lib/engine/random";

export interface Params {
  seed: number;
}

export interface State {
  iteration: number;
  rngState: number;
}

export const algo: StepAlgorithm<Params, State> = {
  init({ seed }) {
    return { iteration: 0, rngState: createRng(seed).state };
  },
  step(s) {
    // PURE: build and return a new state.
    return { ...s, iteration: s.iteration + 1 };
  },
};
`;
  files["algo.test.ts"] = `import { describe, expect, it } from "vitest";
import { algo } from "./algo";

describe("${slug}", () => {
  it("steps without mutating the previous state", () => {
    const s0 = algo.init({ seed: 1 });
    const frozen = JSON.stringify(s0);
    const s1 = algo.step(s0);
    expect(JSON.stringify(s0)).toBe(frozen);
    expect(s1.iteration).toBe(1);
  });
});
`;
  files["playground.tsx"] = `"use client";

import { useState } from "react";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { algo, type Params } from "./algo";

export default function Playground() {
  const [params] = useState<Params>({ seed: 1 });
  const run = useStepper(algo, params);
  return (
    <div className="playground">
      <p className="text-muted">TODO: design the playground with the user first. Iteration {run.state.iteration}</p>
      <PlayerControls run={run} />
    </div>
  );
}
`;
}

for (const [rel, content] of Object.entries(files)) {
  const path = join(dir, rel);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}
console.log(`created content/algorithms/${slug}/ (${Object.keys(files).join(", ")})`);
execFileSync(process.execPath, [join(WEB, "scripts", "gen-registry.mjs")], { stdio: "inherit" });
