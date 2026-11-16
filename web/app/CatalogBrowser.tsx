"use client";

import Link from "next/link";
import { useState } from "react";
import type { CatalogItem } from "@/lib/content";

interface FamilyColumn {
  family: string;
  label: string;
  items: CatalogItem[];
}

function matches(item: CatalogItem, q: string) {
  if (!q) return true;
  const hay = [item.title, item.slug, item.summary ?? "", ...item.tags].join(" ").toLowerCase();
  return q
    .toLowerCase()
    .split(/\s+/)
    .every((word) => hay.includes(word));
}

/** Families left→right in learning order: classic ML → NN → deep → generative/RL/search. */
export function CatalogBrowser({ catalog }: { catalog: FamilyColumn[] }) {
  const [query, setQuery] = useState("");
  const visible = catalog.map((f) => ({ ...f, items: f.items.filter((i) => matches(i, query.trim())) }));
  const empty = visible.every((f) => f.items.length === 0);

  return (
    <section aria-label="Algorithms" className="mt-12">
      <label className="block max-w-sm">
        <span className="sr-only">Filter algorithms</span>
        <input
          type="search"
          className="input h-11 w-full px-3 text-base"
          placeholder="Filter by name or tag, e.g. backprop"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </label>

      {empty ? (
        <p className="mt-10 text-ink-soft">
          Nothing matches “{query}”. Try a broader word like “tree”, “network” or “search”.
        </p>
      ) : (
        <div className="mt-10 grid gap-x-10 gap-y-12 sm:grid-cols-2 lg:grid-cols-4">
          {visible.map((col) => (
            <div key={col.family}>
              <h2 className="border-b-2 border-ink pb-2 text-base font-bold">{col.label}</h2>
              <ul className="mt-1">
                {col.items.map((item) =>
                  item.status === "planned" ? (
                    <li key={item.slug} className="flex items-baseline gap-2.5 py-2 text-ink-faint">
                      <span aria-hidden="true" className="inline-block size-2 shrink-0 translate-y-[-1px] rounded-full border border-current" />
                      <span>
                        {item.title}
                        <span className="sr-only"> (planned)</span>
                      </span>
                    </li>
                  ) : (
                    <li key={item.slug}>
                      <Link href={`/algorithms/${item.slug}`} prefetch={true} className="group flex items-baseline gap-2.5 py-2">
                        <span aria-hidden="true" className="inline-block size-2 shrink-0 translate-y-[-1px] rounded-full bg-ink" />
                        <span>
                          <span className="font-semibold underline decoration-transparent underline-offset-4 group-hover:decoration-ink">
                            {item.title}
                          </span>
                          {item.summary && <span className="mt-0.5 block text-sm leading-snug text-ink-soft">{item.summary}</span>}
                        </span>
                      </Link>
                    </li>
                  ),
                )}
                {col.items.length === 0 && <li className="py-2 text-sm text-ink-faint">No matches here</li>}
              </ul>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
