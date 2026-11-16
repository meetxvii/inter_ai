import { readFileSync } from "node:fs";
import { join } from "node:path";
import { highlight } from "@/lib/content/highlight";
import { CodeTabs, type CodeTab } from "./CodeTabs";

const LABELS: Record<string, string> = {
  "scratch.py": "From scratch (NumPy)",
  "library.py": "With libraries",
};

/** Tabs over content/algorithms/<slug>/code/*.py, highlighted on the server. */
export async function CodePanel({ slug, files }: { slug: string; files: string[] }) {
  const tabs: CodeTab[] = await Promise.all(
    files.map(async (file) => {
      const source = readFileSync(join(process.cwd(), "content", "algorithms", slug, "code", file), "utf8");
      return { file, label: LABELS[file] ?? file, source, html: await highlight(source.trimEnd(), "python") };
    }),
  );
  return <CodeTabs tabs={tabs} />;
}
