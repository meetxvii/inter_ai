import { defineLosses } from "@/lib/content/types";

// A tokenizer has no loss to minimise at inference time. The "objective" is the design choice that plays that role:
// how big the vocabulary is and how it was learned. Metrics say what that choice costs and buys.
export default defineLosses({
  intro:
    "A tokenizer is trained once, before the model, and never updated. The knob that matters is the **vocabulary size** (how many merges you allow). It trades shorter sequences against a bigger embedding table and rarer, worse-trained tokens.",
  tryThis:
    "Click 0 merges, then 47 merges. Vocabulary grows from 27 to 74 rows and the training paragraph shrinks from 300 tokens to 89, but the held-out sentence only shrinks from 66 to 32. Characters per token on unseen text goes from 1.00 to 2.06, and 62% of its tokens are still single characters. The number 2026 never merges: it was not in the training text.",
  groups: [
    {
      title: "Vocabulary design choices",
      kind: "objective",
      entries: [
        { id: "char-level", name: "Character-level (no merges)", formula: "$|V| = |\\text{alphabet}|$", what: "Every character is a token. Nothing is ever out-of-vocabulary, but sequences are as long as the text.", pros: ["Tiny embedding table", "Handles any word, typo or language"], cons: ["Long sequences: attention cost grows with length squared", "The model must learn spelling from scratch"] },
        { id: "bpe-small", name: "BPE, small vocabulary", formula: "$|V| = |\\text{alphabet}| + m,\; m \\text{ small}$", what: "A few frequent pairs are merged. Sequences shrink a little, and most rare words still split into many pieces.", pros: ["Cheap embeddings", "Robust to rare words"], cons: ["Still long sequences", "Common words are not single tokens"] },
        { id: "bpe-large", name: "BPE, large vocabulary", formula: "$|V| = |\\text{alphabet}| + m,\; m \\text{ large}$", what: "Many merges: common words and subwords become single tokens. Production tokenizers use tens to hundreds of thousands of entries.", pros: ["Short sequences, lower attention cost", "Frequent words get a stable embedding"], cons: ["Big embedding and output matrices", "Rare tokens are seen too seldom to train well", "Odd glitch tokens"], standard: true },
        { id: "bpe-domain", name: "BPE trained on the wrong text", formula: "$\\text{merges} \\sim \\text{train distribution}$", what: "Merges reflect the training text. Text from another language, code or number formats splits into many tiny pieces.", pros: ["Cheap to train on what you have"], cons: ["Poor compression on other domains", "Higher cost and worse quality for those users"] },
      ],
    },
    {
      title: "Tokenizer metrics",
      kind: "metric",
      entries: [
        { id: "vocab-size", name: "Vocabulary size", formula: "$|V|$", what: "Rows in the embedding table and columns in the output layer. Each costs parameters and memory.", pros: ["Directly sets embedding cost"], cons: ["Says nothing about how well text compresses"] },
        { id: "chars-per-token", name: "Characters per token", formula: "$\\frac{\\#\\text{characters}}{\\#\\text{tokens}}$", what: "Compression on a text sample. Higher means shorter sequences, so lower cost and more text in the context window.", pros: ["Easy to compute", "Maps straight to cost"], cons: ["Depends heavily on the sample's language and domain"], standard: true },
        { id: "sequence-length", name: "Sequence length", formula: "$n = \\#\\text{tokens}$", what: "Attention compute grows with $n^2$ and the KV cache with $n$, so token count is the quantity you pay for.", pros: ["Directly tied to latency and price"], cons: ["Only comparable on the same text"] },
        { id: "single-char-share", name: "Single-character share", formula: "$\\frac{\\#\\text{single-char tokens}}{\\#\\text{tokens}}$", what: "How much of the text fell back to raw characters. A high share on a domain means the tokenizer does not know it.", pros: ["Flags out-of-domain text early"], cons: ["A proxy, not a quality score"] },
        { id: "fertility", name: "Fertility (tokens per word)", formula: "$\\frac{\\#\\text{tokens}}{\\#\\text{words}}$", what: "Average pieces per word. Compare across languages to see who pays more for the same meaning.", pros: ["Exposes unequal cost between languages"], cons: ["Needs a sensible definition of a word"] },
      ],
    },
  ],
});
