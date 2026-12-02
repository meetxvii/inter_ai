import type { MDXComponents } from "mdx/types";
import { Example, KeyIdea, Term, Terms } from "@/components/explain/Callouts";

/** Global MDX element mapping. Prose styling comes from the .prose-ai wrapper. */
const components: MDXComponents = {
  // Section titles belong to the page template; MDX headings start at h3.
  h1: (props) => <h3 {...props} />,
  h2: (props) => <h3 {...props} />,
  // explain.mdx building blocks (server components; widgets come per module via `components`).
  Example,
  KeyIdea,
  Terms,
  Term,
};

export function useMDXComponents(): MDXComponents {
  return components;
}
