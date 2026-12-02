import type { ReactNode } from "react";

/**
 * Building blocks for explain.mdx (registered globally in mdx-components.tsx).
 * Ink and rules only: colour stays reserved for data.
 */

/** A concrete, everyday use of the idea. */
export function Example({ title, children }: { title: string; children: ReactNode }) {
  return (
    <aside className="callout">
      <p className="callout-label">Real-world example · {title}</p>
      <div className="callout-body">{children}</div>
    </aside>
  );
}

/** The one sentence to remember from a section. */
export function KeyIdea({ children }: { children: ReactNode }) {
  return (
    <aside className="callout callout-key">
      <p className="callout-label">Key idea</p>
      <div className="callout-body">{children}</div>
    </aside>
  );
}

/** A glossary: wrap several <Term word="…">plain meaning</Term>. */
export function Terms({ children }: { children: ReactNode }) {
  return <dl className="terms">{children}</dl>;
}

export function Term({ word, children }: { word: string; children: ReactNode }) {
  return (
    <div>
      <dt>{word}</dt>
      <dd>{children}</dd>
    </div>
  );
}
