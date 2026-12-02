import type { Metadata } from "next";
import Link from "next/link";
import { JetBrains_Mono, Schibsted_Grotesk, Source_Serif_4 } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import "./losses.css";

/** All content is static: fail dev/build if any page needs request-time rendering. */
export const ensureStatic = "navigation";

const grotesk = Schibsted_Grotesk({ variable: "--font-grotesk", subsets: ["latin"] });
const serif = Source_Serif_4({ variable: "--font-serif-body", subsets: ["latin"] });
const code = JetBrains_Mono({ variable: "--font-code", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "inter_ai", template: "%s | inter_ai" },
  description: "AI algorithms you can run step by step: playgrounds, animated explainers, code, cheat sheets and interview questions.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${grotesk.variable} ${serif.variable} ${code.variable}`}>
      {/* Browser extensions stamp attributes on <body> (e.g. data-atm-ext-installed). This only
          silences <body>'s own attributes; mismatches deeper in the tree still warn. */}
      <body className="min-h-screen flex flex-col" suppressHydrationWarning>
        <header className="site-header">
          <div className="frame flex h-14 items-center justify-between">
            <Link href="/" className="wordmark">
              inter_ai
            </Link>
            <nav aria-label="Main" className="flex gap-6">
              <Link href="/" className="text-sm font-semibold text-ink-soft hover:text-ink">
                All algorithms
              </Link>
              <Link href="/exam" className="text-sm font-semibold text-ink-soft hover:text-ink">
                Exam
              </Link>
            </nav>
          </div>
        </header>
        <main className="flex-1">{children}</main>
      </body>
    </html>
  );
}
