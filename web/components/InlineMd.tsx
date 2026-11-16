import katex from "katex";
import { Fragment } from "react";

/**
 * Renders the inline-markdown subset used in meta.ts strings:
 * `code`, **bold**, $math$ (KaTeX).
 */
const TOKEN = /(`[^`]+`|\*\*[^*]+\*\*|\$[^$]+\$)/g;

export function InlineMd({ text }: { text: string }) {
  const parts = text.split(TOKEN).filter(Boolean);
  return (
    <span className="inline-md">
      {parts.map((part, i) => {
        if (part.startsWith("`")) return <code key={i}>{part.slice(1, -1)}</code>;
        if (part.startsWith("**")) return <strong key={i}>{part.slice(2, -2)}</strong>;
        if (part.startsWith("$") && part.length > 2) {
          const html = katex.renderToString(part.slice(1, -1), { throwOnError: false });
          return <span key={i} dangerouslySetInnerHTML={{ __html: html }} />;
        }
        return <Fragment key={i}>{part}</Fragment>;
      })}
    </span>
  );
}
