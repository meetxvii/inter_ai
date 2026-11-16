import { cacheLife } from "next/cache";
import { codeToHtml } from "shiki";

/** Server-side syntax highlighting. Cached by (code, lang), so edits produce fresh entries. */
export async function highlight(code: string, lang: string): Promise<string> {
  "use cache";
  cacheLife("max");
  return codeToHtml(code, {
    lang,
    themes: { light: "github-light-default", dark: "github-dark-default" },
    defaultColor: false,
  });
}
