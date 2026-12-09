import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "tokenization",
  title: "Tokenization (BPE)",
  family: "llms-agents",
  summary: "Byte-pair encoding learns subword pieces by repeatedly merging the most frequent adjacent pair, trading sequence length against vocabulary size.",
  tags: ["llm", "tokenizer", "bpe", "subword", "vocabulary"],
  prereqs: ["embeddings"],
  related: ["llm-decoding", "llm-inference", "transformer"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [
    { id: "MergeLoop", title: "The merge loop: count pairs, merge the best, repeat" },
    { id: "RareAndNumbers", title: "Why rare words and numbers split into many pieces" },
    { id: "VocabCost", title: "What a bigger vocabulary buys and what it costs" },
  ],
  cheatsheet: {
    time: { train: "$O(m \\cdot N)$ for $m$ merges over $N$ symbols (naive; real implementations use priority queues)", predict: "$O(m \\cdot L)$ per word of length $L$ when applying merges in order" },
    space: "Merge table of $m$ pairs, plus the embedding table of $|V|$ rows in the model",
    equations: [
      "Merge: pick $(a,b) = \\arg\\max_{(x,y)} \\text{count}(x,y)$, add token $ab$, replace every adjacent $a\\,b$",
      "Compression $= \\dfrac{\\#\\text{characters}}{\\#\\text{tokens}}$",
      "Attention cost $\\propto n^2$ in the token count $n$",
    ],
    hyperparams: [
      { name: "Vocabulary size (merges)", effect: "More merges shorten sequences but enlarge the embedding and output matrices and leave rare tokens undertrained." },
      { name: "Training corpus", effect: "Merges follow the corpus. Another language or domain tokenises poorly." },
      { name: "Pre-tokenisation rule", effect: "Splitting on whitespace and punctuation first stops merges crossing word boundaries." },
      { name: "Byte fallback", effect: "Starting from bytes guarantees every string is encodable." },
    ],
    assumptions: ["Frequent pairs are worth a token", "The training text resembles production text", "Whitespace or byte-level pre-splitting is acceptable"],
    failureModes: ["Numbers split inconsistently, so arithmetic is harder", "Non-English text costs several times more tokens", "Glitch tokens: rare strings that were barely trained", "Changing the tokenizer invalidates a trained model"],
    useWhen: ["You need an open vocabulary with a fixed-size table", "You want short sequences for common text"],
    avoidWhen: ["The task is character-level (spelling, ciphers) and you cannot add byte fallback", "You need exact, reversible alignment with characters"],
  },
  interview: [
    { level: "basic", q: "What problem does subword tokenization solve?", a: "Word vocabularies cannot cover rare words, names and typos; character vocabularies make sequences very long. Subwords keep common words whole and split rare ones into known pieces, so nothing is out-of-vocabulary." },
    { level: "basic", q: "Describe how BPE training works.", a: "Start from characters. Count adjacent pairs, merge the most frequent one into a new token, and repeat until you reach the target vocabulary size. The ordered list of merges is the tokenizer." },
    { level: "basic", q: "How do you tokenise new text with BPE?", a: "Split into characters (or bytes), then apply the learned merges in the order they were learned. Words never seen in training fall back to smaller pieces." },
    { level: "intermediate", q: "Why does vocabulary size matter for cost?", a: "Larger vocabularies produce shorter sequences, which cuts attention compute and KV-cache size. But the embedding and output matrices grow with $|V|$, and rare tokens get few training examples." },
    { level: "intermediate", q: "Why are numbers and non-English text a problem?", a: "Merges follow training frequency. Numbers and low-resource languages are rare in the corpus, so they split into many small pieces: more tokens (higher cost), shorter effective context, and weaker arithmetic." },
    { level: "intermediate", q: "BPE, WordPiece and Unigram: what differs?", a: "BPE merges by raw pair frequency. WordPiece picks merges that maximise training-data likelihood. Unigram starts large and prunes tokens, choosing a segmentation probabilistically. All produce subword vocabularies." },
    { level: "advanced", q: "What is byte-level BPE and why use it?", a: "Run BPE over UTF-8 bytes instead of characters. The base alphabet is 256 bytes, so any string can be encoded and there is no unknown token." },
    { level: "advanced", q: "What are glitch tokens?", a: "Tokens that exist in the vocabulary but were almost never seen during model training (they came from the tokenizer's corpus, not the model's). Their embeddings are poorly trained and prompts containing them can behave oddly." },
    { level: "advanced", q: "Can you swap the tokenizer of a trained model?", a: "Not without retraining or heavy adaptation. Embeddings and output weights are tied to token ids, so a new tokenizer needs new embeddings, usually followed by continued training." },
  ],
});
