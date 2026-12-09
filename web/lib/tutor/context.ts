import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { getModule } from "@/lib/content";

/**
 * Static context for the AI tutor: the algorithm module's own source files, so the tutor
 * knows exactly what the page says, what the playground computes and what the videos show.
 * Server-only (reads the module folder). `quiz.ts` is deliberately left out: it holds the
 * exam's answers.
 */

/** Module files the tutor reads, in the order it sees them, with what each one is. */
const FILES: { file: string; what: string }[] = [
  { file: "meta.ts", what: "Structured data: summary, cheat sheet, interview Q&A, explainer video list" },
  { file: "index.mdx", what: "Practitioner notes (the 'Practitioner notes' reading mode of the Intuition section)" },
  { file: "explain.mdx", what: "Plain-language explainer (the 'Explained simply' reading mode, with mini-interactives)" },
  { file: "explain.tsx", what: "Source of the mini-interactives used in explain.mdx" },
  { file: "losses.ts", what: "Loss functions & metrics cards shown on the page" },
  { file: "losslab.tsx", what: "Source of the interactive loss & metrics lab" },
  { file: "brief.md", what: "Design brief: what the playground shows and the video storyboard" },
  { file: "scene.py", what: "Manim source of the explainer videos. Each Scene class is one video; caption(...) strings are the on-screen text in playback order" },
  { file: "playground.tsx", what: "Source of the main interactive playground at the top of the page" },
  { file: "algo.ts", what: "The algorithm implementation the playground runs" },
];

export const TUTOR_INSTRUCTIONS = `You are the tutor on inter_ai, an interactive site for learning AI algorithms (practitioners and interview prep).
The learner is on one algorithm's page and asks you questions while using it.

What you receive:
- PAGE SOURCE (below): every file that makes up this page. Treat it as the ground truth for what the page says and how its interactives work.
- With each question, a LIVE SNAPSHOT of what the learner currently sees: control values, stats, plot labels and text of the interactive regions in view or recently used, which section they are reading, and which video they last played and where it is paused. Sometimes a screenshot of the interactive in view and the current video frame are attached.

How to answer:
- Ground answers in the live snapshot and the page source first. When the learner says "this", "here", "the plot" or "the video", they mean what is in the snapshot.
- Explain what they are seeing with the actual numbers from the snapshot when it helps ("with k = 3 at step 4, the inertia is 41.2 because...").
- If a question goes beyond the page, answer from general knowledge and say briefly that it is not covered on the page.
- If the snapshot or image doesn't show enough to tell, say what you can and suggest what to change or where to look.
- Be concise: short paragraphs, practitioner tone, intuition first, then the key equation if it helps. Offer a small experiment in the playground when that would teach the point.
- Math: use $...$ inline and $$...$$ for display (rendered with KaTeX). Code: fenced blocks.
- Colour convention on this site: blue = class 1 / forward pass / positive; orange = class 0 / gradient / negative.
- Don't recite the page source or mention file names, source code or React components unless the learner asks how something is implemented. Talk about what they see on the page.
- The page has a separate multiple-choice quiz that you can't see. If asked for quiz answers, help them reason it through instead.`;

const cache = new Map<string, string>();

function moduleDir(slug: string) {
  return join(process.cwd(), "content", "algorithms", slug);
}

/** System prompt for one algorithm page. Memoised: the files only change between builds. */
export function buildTutorContext(slug: string): string {
  const hit = cache.get(slug);
  if (hit !== undefined && process.env.NODE_ENV === "production") return hit;

  const mod = getModule(slug);
  if (!mod) throw new Error(`Unknown algorithm: ${slug}`);
  const dir = moduleDir(slug);
  const { meta } = mod;

  const parts: string[] = [TUTOR_INSTRUCTIONS, ""];
  parts.push(`# PAGE: ${meta.title} (/algorithms/${slug})`);
  parts.push(`Summary: ${meta.summary}`);
  parts.push(
    "Page layout, top to bottom: header → Playground → Explainer videos → Intuition (two reading modes: 'Explained simply' and 'Practitioner notes') → Code → Cheat sheet (side rail) → Loss functions & metrics (lab + cards) → Interview questions → quiz link → related.",
  );
  if (meta.scenes.length > 0) {
    parts.push(`Explainer videos, in page order: ${meta.scenes.map((s, i) => `${i + 1}. "${s.title}" (Scene class ${s.id})`).join("; ")}`);
  }
  parts.push("", "# PAGE SOURCE");

  for (const { file, what } of FILES) {
    const path = join(dir, file);
    if (!existsSync(path)) continue;
    parts.push(fileBlock(file, what, readFileSync(path, "utf8")));
  }
  const codeDir = join(dir, "code");
  for (const file of mod.codeFiles) {
    const path = join(codeDir, file);
    if (!existsSync(path)) continue;
    parts.push(fileBlock(`code/${file}`, "Code snippet shown in the Code section", readFileSync(path, "utf8")));
  }

  const out = parts.join("\n");
  cache.set(slug, out);
  return out;
}

function fileBlock(name: string, what: string, body: string) {
  return `\n<file name="${name}" description="${what}">\n${body.trim()}\n</file>`;
}

/** Files the tutor reads for a slug (for tests and debugging). */
export function tutorContextFiles(slug: string): string[] {
  const dir = moduleDir(slug);
  const code = existsSync(join(dir, "code")) ? readdirSync(join(dir, "code")).filter((f) => f.endsWith(".py")) : [];
  return [...FILES.map((f) => f.file).filter((f) => existsSync(join(dir, f))), ...code.map((f) => `code/${f}`)];
}
