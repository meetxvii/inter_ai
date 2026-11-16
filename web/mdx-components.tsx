import type { MDXComponents } from "mdx/types";

/** Global MDX element mapping. Prose styling comes from the .prose-ai wrapper. */
const components: MDXComponents = {
  // Section titles belong to the page template; MDX headings start at h3.
  h1: (props) => <h3 {...props} />,
  h2: (props) => <h3 {...props} />,
};

export function useMDXComponents(): MDXComponents {
  return components;
}
