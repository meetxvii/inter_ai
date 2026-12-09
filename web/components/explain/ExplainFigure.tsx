import type { ReactNode } from "react";

/**
 * Frame for a mini-interactive inside explain.mdx: a title, the widget, then an
 * optional "Try this" prompt. Uses the UI font, not the serif prose font.
 */
export function ExplainFigure({ title, tryThis, children }: { title: string; tryThis?: ReactNode; children: ReactNode }) {
  return (
    <figure className="explain-figure instrument" data-tutor-region={title}>
      <figcaption className="text-sm font-bold">{title}</figcaption>
      <div className="mt-3">{children}</div>
      {tryThis && (
        <p className="mt-3 border-t border-rule pt-3 text-sm leading-snug text-ink-soft">
          <span className="font-semibold text-ink">Try this: </span>
          {tryThis}
        </p>
      )}
    </figure>
  );
}

/** Square-ish placeholder while data-dependent SVG waits for hydration (see useHydrated). */
export function FigurePlaceholder({ aspect = 1 }: { aspect?: number }) {
  return <div className="w-full rounded-[4px] border border-rule" style={{ aspectRatio: `${1 / aspect}` }} aria-hidden="true" />;
}
