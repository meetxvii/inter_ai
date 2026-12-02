import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "attention",
  title: "Attention",
  family: "deep-architectures",
  summary: "Let each position look at all others and take a weighted average of their values, with weights from how well its query matches their keys.",
  tags: ["self-attention", "query key value", "softmax", "scaled dot-product", "masking", "Transformers"],
  prereqs: ["embeddings"],
  related: ["transformer", "rnn", "lstm-gru"],
  task: "sequence",
  compute: "live",
  status: "rough",
  scenes: [{ id: "QueryKeyValue", title: "Scores, softmax, weighted sum" }],
  cheatsheet: {
    time: { train: "$O(n^2 d)$ per layer for sequence length n", predict: "$O(n^2 d)$; $O(nd)$ per new token with a KV cache" },
    space: "$O(n^2)$ attention weights (FlashAttention avoids storing them)",
    equations: [
      "$\\operatorname{Attention}(Q,K,V) = \\operatorname{softmax}\\!\\big(QK^\\top/\\sqrt{d_k}\\big)\\,V$",
      "$Q = XW_Q,\\ K = XW_K,\\ V = XW_V$",
      "Causal mask: score $= -\\infty$ for $j > i$",
      "Multi-head: concat$(\\text{head}_1..\\text{head}_h)W_O$",
    ],
    hyperparams: [
      { name: "d_k", effect: "Key/query width; dividing by √d_k keeps scores from saturating the softmax." },
      { name: "Heads", effect: "Several attention patterns in parallel, each in a smaller subspace." },
      { name: "Masking", effect: "Causal for generation; padding masks for batches of different lengths." },
    ],
    assumptions: ["Useful relations can be found by dot-product similarity after learned projections"],
    failureModes: ["Quadratic cost in sequence length", "Without positional information it ignores word order", "Unscaled scores saturate the softmax: vanishing gradients"],
    useWhen: ["Sequences where any position may matter to any other (language, code, proteins)", "Cross-attention between modalities (translation, image captioning)"],
    avoidWhen: ["Very long sequences without an efficient variant (sparse, linear, or state-space models)"],
  },
  interview: [
    { level: "basic", q: "What are queries, keys and values?", a: "Each position emits a query (what it's looking for), a key (what it offers to be matched on) and a value (what it passes on). Query-key dot products decide the weights; the output is the weighted sum of values." },
    { level: "basic", q: "Why divide by √d_k?", a: "Dot products of random d-dimensional vectors have variance ∝ d, so large d pushes scores into the softmax's flat, saturated region with tiny gradients. Dividing by √d keeps their variance around 1." },
    { level: "intermediate", q: "Why did attention replace RNNs for language?", a: "Every position connects to every other in one step (no long chains for gradients to vanish through), and all positions are computed in parallel, which suits GPUs. RNNs process tokens one at a time." },
    { level: "intermediate", q: "What does the causal mask do?", a: "It sets scores for future positions to −∞ so each token attends only to itself and earlier tokens; that lets a decoder be trained on whole sequences at once while still generating left to right." },
    { level: "advanced", q: "How do you make attention cheaper for long sequences?", a: "FlashAttention (exact, IO-aware, avoids materialising the n×n matrix), sparse/local windows, low-rank or kernel (linear) attention, KV caching at inference, grouped-query attention to shrink the cache." },
  ],
});
