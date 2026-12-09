import { defineLosses } from "@/lib/content/types";

// For tool calling there is no training loss. The "objective" is the design choice that plays that role:
// how the tool's contract is written. The metrics are how an agent run is scored.
export default defineLosses({
  intro:
    "A tool-calling agent has no loss to minimise at build time. What you control is the **tool contract**: the name, description and argument schema the model reads on every turn. The metrics tell you whether that contract works.",
  tryThis:
    "Select Vague, then Precise + example phrasings. The right-call rate goes from 5 of 12 to 9 of 12, and schema tokens from 12 to 94. Vague and Terse tie at 5 of 12: a one-word description adds nothing the tool name did not already say. Even the best style misses 3 requests (“hot”, “morning”, “plus” are not covered), so descriptions help but do not replace evals.",
  groups: [
    {
      title: "Tool-description styles",
      kind: "objective",
      entries: [
        { id: "desc-vague", name: "Vague description", formula: "$d = \\text{“Looks things up.”}$", what: "A generic sentence that could describe any tool. The model has only the tool name to go on, so selection is close to a guess.", pros: ["Cheapest in tokens"], cons: ["Near-random selection when tools overlap", "Misses requests phrased without the tool's name"] },
        { id: "desc-terse", name: "Terse description", formula: "$d = \\text{“Weather.”}$", what: "One word that repeats the name. Slightly clearer to a human, but adds no new vocabulary for the model to match requests against.", pros: ["Very cheap", "Unambiguous naming"], cons: ["Adds no signal beyond the name", "Fails on any paraphrase"] },
        { id: "desc-precise", name: "Precise description", formula: "$d = \\text{what} + \\text{inputs} + \\text{limits}$", what: "States what the tool does, what it accepts and where it stops (supported cities, units, formats). This is the default recommendation.", pros: ["Tells the model when *not* to call it", "Cuts wrong-argument errors"], cons: ["Costs tokens on every turn", "Still misses unusual phrasings"], standard: true },
        { id: "desc-examples", name: "Precise + coverage words", formula: "$d = \\text{precise} + \\text{synonyms / examples}$", what: "Adds the words users actually use (rain, heat, clock, totals). Raises recall on paraphrases at a further token cost.", pros: ["Best recall of the four", "Cheap to iterate on with an eval set"], cons: ["Longest schema", "Overlapping examples across tools cause wrong-tool errors"] },
      ],
    },
    {
      title: "Agent run metrics",
      kind: "metric",
      entries: [
        { id: "right-call", name: "Tool-selection accuracy", formula: "$\\frac{\\#\\text{correct tool or correct abstention}}{\\#\\text{requests}}$", what: "Did the model call the expected tool, or correctly call none? The first thing to measure on a tool set.", pros: ["Simple and cheap to label", "Catches description problems directly"], cons: ["Ignores argument quality", "Needs a labelled request set"], standard: true },
        { id: "wrong-tool", name: "Wrong-tool rate", formula: "$\\frac{\\#\\text{wrong tool called}}{\\#\\text{requests}}$", what: "A tool ran, but not the right one. More dangerous than a missed call because side effects happen.", pros: ["Separates harmful errors from harmless ones"], cons: ["Rare in small tool sets, so noisy"] },
        { id: "missed-call", name: "Missed-call rate", formula: "$\\frac{\\#\\text{no call when one was needed}}{\\#\\text{requests}}$", what: "The model answered from memory instead of calling the tool. Shows up as confident but stale or invented facts.", pros: ["Flags hallucination risk"], cons: ["Looks fine in the transcript unless you check"] },
        { id: "schema-tokens", name: "Schema tokens per request", formula: "$\\sum_{\\text{tools}} \\text{tokens}(d_i)$", what: "Tool descriptions and schemas are sent on every model turn, so they are a fixed per-turn cost that grows with the number of tools.", pros: ["Directly tied to cost and latency"], cons: ["Says nothing about quality alone"] },
        { id: "steps", name: "Steps to answer", formula: "$\\#\\text{model turns until final}$", what: "How many model turns a task takes. Retries after tool errors and sequential dependencies both add turns.", pros: ["Shows loops and retries at a glance"], cons: ["Fewer is not always better: parallel calls cut turns, not work"] },
      ],
    },
  ],
});
