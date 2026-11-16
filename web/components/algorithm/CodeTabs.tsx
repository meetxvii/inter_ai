"use client";

import { useState } from "react";

export interface CodeTab {
  file: string;
  label: string;
  source: string;
  html: string;
}

export function CodeTabs({ tabs }: { tabs: CodeTab[] }) {
  const [active, setActive] = useState(0);
  const [copied, setCopied] = useState(false);
  if (tabs.length === 0) return null;
  const tab = tabs[active];

  const copy = async () => {
    await navigator.clipboard.writeText(tab.source);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="instrument overflow-hidden">
      <div className="flex items-end justify-between gap-2 border-b border-rule px-2">
        <div role="tablist" aria-label="Code examples" className="flex overflow-x-auto">
          {tabs.map((t, i) => (
            <button
              key={t.file}
              role="tab"
              id={`code-tab-${i}`}
              aria-selected={i === active}
              aria-controls="code-panel"
              className="tab whitespace-nowrap"
              onClick={() => setActive(i)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <button className="btn mb-1.5 h-8 text-xs" onClick={copy} aria-live="polite">
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <div
        id="code-panel"
        role="tabpanel"
        aria-labelledby={`code-tab-${active}`}
        className="code-block max-h-[32rem] overflow-y-auto"
        dangerouslySetInnerHTML={{ __html: tab.html }}
      />
    </div>
  );
}
