import { defineLosses } from "@/lib/content/types";

// Decoding has no training loss: the model is fixed. The "objective" is the decoding rule that turns its
// probabilities into text. The metrics are how you tell a good rule from a bad one.
export default defineLosses({
  intro:
    "The model only produces a probability for every possible next token. **Decoding** is the rule that turns that distribution into one choice, again and again. The rule, not the model, decides whether text loops, rambles or reads well.",
  tryThis:
    "Click Greedy, then Temperature 0.5, then Temperature 2.0. Greedy writes “the cat .” on loop: 13% distinct bigrams and 87% repeated 3-grams. Temperature 0.5 has the lowest perplexity of all six rules (3.1) and 65% distinct bigrams. Temperature 2.0 is the most diverse (91%) but its perplexity jumps to 12.9 and the sentences stop making sense. Perplexity alone would have picked the wrong rule.",
  groups: [
    {
      title: "Decoding rules",
      kind: "objective",
      entries: [
        { id: "greedy", name: "Greedy", formula: "$y_t = \\arg\\max_v p(v \\mid y_{<t})$", what: "Always take the most probable token. Deterministic and fast, but a single locally best choice can lead into a loop.", pros: ["Deterministic and reproducible", "Good for extraction and short factual answers"], cons: ["Repeats itself in open-ended text", "Misses better sequences that start with a less likely word"] },
        { id: "temperature", name: "Temperature sampling", formula: "$p_T(v) = \\dfrac{e^{z_v / T}}{\\sum_u e^{z_u / T}}$", what: "Divide the logits by $T$ before the softmax. $T<1$ sharpens (closer to greedy), $T>1$ flattens (more random). $T=1$ is the model's own distribution.", pros: ["One knob, easy to reason about", "Smoothly trades safety for variety"], cons: ["High $T$ lets rare, wrong tokens through", "Same $T$ behaves differently on peaked and flat distributions"], standard: true },
        { id: "top-k", name: "Top-k", formula: "$V_k = \\text{the } k \\text{ most probable tokens}$", what: "Sample only among the $k$ best tokens (renormalised). Cuts off the long tail, but $k$ is fixed regardless of how confident the model is.", pros: ["Removes absurd low-probability tokens", "Simple"], cons: ["Too many options when the model is sure, too few when it is not"] },
        { id: "top-p", name: "Top-p (nucleus)", formula: "$V_p = \\min\\{V' : \\sum_{v\\in V'} p(v) \\ge p\\}$", what: "Keep the smallest set of tokens whose probability adds up to $p$. The set is small when the model is confident and large when it is unsure.", pros: ["Adapts to the shape of the distribution", "Standard default alongside temperature"], cons: ["Another knob to tune", "Still allows a rare mistake inside the nucleus"] },
      ],
    },
    {
      title: "Text-quality metrics",
      kind: "metric",
      entries: [
        { id: "perplexity", name: "Perplexity", formula: "$\\text{PPL} = 2^{-\\frac1n\\sum_t \\log_2 p(y_t \\mid y_{<t})}$", what: "How surprising the text is to the model itself. Lower means more predictable. It rewards safe, repetitive text, so it cannot be the only metric.", pros: ["Cheap and automatic", "Reveals sampling that wanders off the model's distribution"], cons: ["Repetition scores well", "Says nothing about meaning or usefulness"], standard: true },
        { id: "distinct-n", name: "Distinct-n", formula: "$\\frac{\\#\\text{unique } n\\text{-grams}}{\\#\\text{n-grams}}$", what: "Share of unique word pairs (n=2). Low values mean the text keeps reusing the same phrases.", pros: ["Detects loops and bland text", "No reference text needed"], cons: ["Rewards random noise"] },
        { id: "repetition-rate", name: "Repeated n-gram rate", formula: "$\\frac{\\#\\text{n-grams seen before}}{\\#\\text{n-grams}}$", what: "How much of the text re-uses a phrase from earlier in the same text. Greedy loops show up here first.", pros: ["Directly measures looping"], cons: ["Legitimate repetition (names, refrains) counts too"] },
        { id: "human-eval", name: "Human or model judgement", formula: "$\\text{score} \\in \\{\\text{win},\\text{tie},\\text{loss}\\}$", what: "People (or a strong judge model) compare outputs on helpfulness and coherence. Expensive, but the only metric that checks quality itself.", pros: ["Measures what you actually care about"], cons: ["Slow, costly and noisy", "Judge models have biases"] },
        { id: "task-accuracy", name: "Task accuracy", formula: "$\\frac{\\#\\text{correct}}{\\#\\text{tasks}}$", what: "For tasks with a right answer (maths, code, extraction), count correct outputs. Lower temperature usually helps single answers; sampling several and voting can help more.", pros: ["Objective", "Directly comparable between rules"], cons: ["Needs labelled tasks", "Not defined for open-ended writing"] },
      ],
    },
  ],
});
