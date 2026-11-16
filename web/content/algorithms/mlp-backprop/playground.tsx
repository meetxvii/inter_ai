"use client";

import { useState } from "react";
import { InspectView } from "./InspectView";
import { TrainView } from "./TrainView";

const TABS = [
  { id: "train", label: "Train", hint: "Watch a network learn a 2-D dataset" },
  { id: "inspect", label: "Inspect one step", hint: "Every number in one forward and backward pass" },
] as const;

export default function Playground() {
  const [tab, setTab] = useState<(typeof TABS)[number]["id"]>("train");
  return (
    <div className="instrument">
      <div role="tablist" aria-label="Playground views" className="flex overflow-x-auto border-b border-rule px-3 sm:px-5">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            id={`pg-tab-${t.id}`}
            aria-selected={tab === t.id}
            aria-controls={`pg-panel-${t.id}`}
            title={t.hint}
            className="tab whitespace-nowrap py-3 text-[0.9375rem]"
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>
      {/* Both views stay mounted so switching tabs keeps each run's progress. */}
      {TABS.map((t) => (
        <div key={t.id} role="tabpanel" id={`pg-panel-${t.id}`} aria-labelledby={`pg-tab-${t.id}`} hidden={tab !== t.id} className="p-4 sm:p-6">
          {t.id === "train" ? <TrainView active={tab === "train"} /> : <InspectView active={tab === "inspect"} />}
        </div>
      ))}
    </div>
  );
}
