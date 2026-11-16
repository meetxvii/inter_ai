import Link from "next/link";
import { resolveSlug } from "@/lib/content";

/** Comma-separated algorithm links; roadmap-only entries render as plain "planned" text. */
export function SlugLinks({ slugs }: { slugs: string[] }) {
  return (
    <>
      {slugs.map((slug, i) => {
        const ref = resolveSlug(slug);
        return (
          <span key={slug}>
            {i > 0 && ", "}
            {ref.available ? (
              <Link href={`/algorithms/${slug}`} prefetch={true} className="font-semibold text-ink underline decoration-rule underline-offset-4 hover:decoration-ink">
                {ref.title}
              </Link>
            ) : (
              <span title="Planned, not written yet">
                {ref.title} <span className="text-ink-faint">(planned)</span>
              </span>
            )}
          </span>
        );
      })}
    </>
  );
}
