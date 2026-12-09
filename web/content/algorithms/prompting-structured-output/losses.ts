import { defineLosses } from "@/lib/content/types";

// Structured output has no training loss. The "objective" is the output-handling policy; the metrics are what
// each policy delivers. Rates are inputs (set the sliders to your own measured numbers), not claims about a model.
export default defineLosses({
  intro:
    "When code consumes a model's reply, the question is what happens when the reply is not what you asked for. The **output-handling policy** (trust it, validate it, retry, repair, constrain it) decides whether bad outputs reach your system silently, loudly or never. Set the per-attempt validity rate to your own measured number; the rest is arithmetic.",
  tryThis:
    "At the default 80% per-attempt validity, “trust the reply” silently passes 20% bad output; fail-closed turns the same 20% into detected errors. One retry gives 96% valid for 1.2 calls on average; three retries give 99.84% for 1.25 calls. Add a tolerant parser (half the failures are cosmetic) and two retries reach 99.9% for 1.11 calls, cheaper than three plain retries. Drag validity down to 60%: three plain retries reach 97.4% in 1.62 calls, while tolerant parsing plus two retries reaches 99.2% in 1.24 calls.",
  groups: [
    {
      title: "Output-handling policies",
      kind: "objective",
      entries: [
        { id: "trust", name: "Trust the reply", formula: "$P(\\text{valid}) = p$", what: "Parse whatever comes back and use it. Cheapest, and bad outputs pass silently into your system.", pros: ["One call, no extra code"], cons: ["Silent failures reach users or downstream services"] },
        { id: "validate", name: "Validate and fail closed", formula: "$P(\\text{error}) = 1 - p$", what: "Check the reply against a schema and raise an error when it fails. Same success rate, but failures become visible and can be handled.", pros: ["No silent bad data", "No extra model calls"], cons: ["Every failure becomes a user-facing error"] },
        { id: "retry", name: "Validate and retry with feedback", formula: "$P(\\text{valid}) = 1 - (1-p)^{k+1}$", what: "On failure, send the model the validator's error and ask again, up to $k$ retries. Each retry re-sends the prompt, the failed reply and the feedback.", pros: ["Failures shrink geometrically", "Error messages teach the model what to fix"], cons: ["More calls, more tokens, more latency", "Needs a retry cap"], standard: true },
        { id: "tolerant", name: "Tolerant parser, then retry", formula: "$p' = p + (1-p)\\,c$", what: "Strip code fences and prose around the JSON before parsing, so cosmetic failures cost nothing. Only real failures trigger a retry.", pros: ["Fewer retries for the same reliability", "Never invents values"], cons: ["Cannot repair wrong types or missing fields"] },
        { id: "constrained", name: "Schema-constrained decoding", formula: "$P(\\text{valid structure}) = 1$", what: "The decoder only allows tokens that keep the output schema-valid, so structure is correct by construction. Provider support varies; it does not make the values correct.", pros: ["No parse failures, no retries", "One call"], cons: ["Valid shape can still hold wrong values", "Limited schema features; provider-specific"] },
      ],
    },
    {
      title: "Output-quality metrics",
      kind: "metric",
      entries: [
        { id: "valid-rate", name: "Valid-output rate", formula: "$P(\\text{caller holds a valid object})$", what: "How often the pipeline ends with an object that satisfies the schema. The headline reliability number.", pros: ["Direct and easy to track"], cons: ["Valid shape is not the same as correct content"], standard: true },
        { id: "silent-rate", name: "Silent bad-output rate", formula: "$P(\\text{bad and undetected})$", what: "Bad outputs that nothing noticed. The most dangerous kind: they look like success.", pros: ["Targets the failures that hurt most"], cons: ["Only counts what your validator can define as bad"] },
        { id: "detected-rate", name: "Detected-failure rate", formula: "$P(\\text{error surfaced})$", what: "Failures caught and reported instead of passed on. Higher than zero is fine: it means the system noticed.", pros: ["Tells you how often fallback paths run"], cons: ["Needs a fallback plan (retry, default, human review)"] },
        { id: "expected-calls", name: "Expected model calls", formula: "$\\sum_{i=0}^{k} (1-p)^i$", what: "Average calls per request. Barely above 1 when $p$ is high, so retries are cheap insurance.", pros: ["Predicts latency and cost"], cons: ["Assumes attempts are independent; real failures repeat"] },
        { id: "expected-tokens", name: "Expected tokens", formula: "$\\sum_i (1-p)^i\\,[T_0 + i(T_1 + T_F) + T_1]$", what: "Token cost including the growing history: each retry re-sends the prompt, earlier failed replies and the feedback.", pros: ["Shows retries cost more than their count"], cons: ["Needs your real prompt and reply sizes"] },
      ],
    },
  ],
});
