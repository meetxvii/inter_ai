import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "embeddings",
  title: "Embeddings",
  family: "deep-architectures",
  summary: "Represent each discrete item, such as a word, as a learned dense vector, placed so that items used in similar contexts end up close together.",
  tags: ["word2vec", "skip-gram", "negative sampling", "cosine similarity", "representation learning", "NLP"],
  prereqs: ["logistic-regression"],
  related: ["attention", "transformer", "pca"],
  task: "sequence",
  compute: "live",
  status: "rough",
  scenes: [{ id: "ContextPull", title: "Words that share contexts move together" }],
  cheatsheet: {
    time: { train: "$O(\\text{pairs} \\cdot (k+1) \\cdot d)$ per epoch with k negatives", predict: "$O(d)$ lookup" },
    space: "$O(|V| d)$",
    equations: [
      "Skip-gram NS: $\\log\\sigma(u_c^\\top v_w) + \\sum_{i=1}^{k} \\log\\sigma(-u_{n_i}^\\top v_w)$",
      "Negatives drawn ∝ $f(w)^{3/4}$",
      "Cosine $\\cos(a,b) = a^\\top b / (\\|a\\|\\|b\\|)$",
      "Embedding layer = one-hot × matrix = row lookup",
    ],
    hyperparams: [
      { name: "Dimension d", effect: "50–300 for word2vec; thousands inside large Transformers." },
      { name: "Window", effect: "Small windows capture syntax-like similarity, larger ones topic-like similarity." },
      { name: "Negatives k", effect: "5–20 for small corpora, 2–5 for large." },
    ],
    assumptions: ["Distributional hypothesis: similar contexts ⇒ similar meaning"],
    failureModes: ["Static embeddings give 'bank' one vector for every sense", "Rare words get poor vectors", "Embeddings absorb biases from the corpus"],
    useWhen: ["Any categorical input with many values (words, products, users)", "Similarity search and retrieval"],
    avoidWhen: ["Few categories (one-hot is fine)", "Meaning depends on context (use contextual embeddings from a Transformer)"],
  },
  interview: [
    { level: "basic", q: "Why not just use one-hot vectors?", a: "One-hot vectors are huge and every pair is equally dissimilar, so nothing is shared between related words. Dense embeddings are compact and put related items near each other, so what's learned about one transfers to its neighbours." },
    { level: "basic", q: "What is the distributional hypothesis?", a: "Words that appear in similar contexts tend to have similar meanings. word2vec turns it into an objective: predict a word's neighbours from the word." },
    { level: "intermediate", q: "Why negative sampling?", a: "A full softmax over the vocabulary is expensive. Negative sampling turns it into a few binary classifications: is this (word, context) pair real, or a randomly drawn fake? Cost per update goes from |V| to k + 1." },
    { level: "intermediate", q: "Why cosine similarity rather than Euclidean distance?", a: "Vector length often tracks frequency rather than meaning; cosine compares direction only." },
    { level: "advanced", q: "How do word2vec embeddings differ from a Transformer's?", a: "word2vec gives one static vector per word. A Transformer produces contextual embeddings: the same word gets different vectors in different sentences ('river bank' vs 'bank account')." },
  ],
});
