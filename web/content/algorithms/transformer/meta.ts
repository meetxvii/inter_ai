import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "transformer",
  title: "Transformer",
  family: "deep-architectures",
  summary: "A stack of blocks, each mixing information across positions with multi-head attention and then transforming each position with a small MLP, glued by residuals and layer norm.",
  tags: ["Transformer", "multi-head attention", "positional encoding", "layer norm", "GPT", "BERT", "LLM"],
  prereqs: ["attention", "embeddings", "batch-norm"],
  related: ["attention", "resnet", "embeddings"],
  task: "sequence",
  compute: "live",
  status: "rough",
  scenes: [{ id: "BlockDiagram", title: "Inside one Transformer block" }],
  cheatsheet: {
    time: { train: "$O(L(n^2 d + n d^2))$ per sequence for L layers", predict: "Autoregressive: one token at a time, $O(nd)$ per token per layer with a KV cache" },
    space: "$\\approx 12 L d^2$ parameters (attention $4d^2$ + MLP $8d^2$ per layer)",
    equations: [
      "$h = x + \\operatorname{MHA}(\\operatorname{LN}(x))$, $y = h + \\operatorname{MLP}(\\operatorname{LN}(h))$ (pre-norm)",
      "$PE_{(p,2i)} = \\sin(p/10000^{2i/d})$, $PE_{(p,2i+1)} = \\cos(\\cdot)$",
      "MLP: $W_2\\,\\operatorname{GELU}(W_1 h)$, hidden width $4d$",
    ],
    hyperparams: [
      { name: "Layers L, width d, heads h", effect: "Scale together; loss falls predictably with parameters, data and compute (scaling laws)." },
      { name: "Context length", effect: "Attention cost grows with n²; positional scheme (sinusoidal, learned, RoPE, ALiBi) affects extrapolation." },
      { name: "Learning-rate warm-up", effect: "Essential for stable training, especially post-norm." },
    ],
    assumptions: ["Lots of data and compute", "Order is supplied by positional information"],
    failureModes: ["Quadratic attention cost for long inputs", "Training instability without warm-up / pre-norm", "Hallucination: fluent but unsupported output"],
    useWhen: ["Language, code, speech, vision (ViT), proteins: almost any sequence or set"],
    avoidWhen: ["Tiny datasets with no pre-trained model", "Strict latency/memory budgets for very long sequences"],
  },
  interview: [
    { level: "basic", q: "What are the parts of a Transformer block?", a: "Multi-head self-attention (mix information across positions) and a position-wise feed-forward network (transform each position), each wrapped with a residual connection and layer normalisation." },
    { level: "basic", q: "Why do Transformers need positional encodings?", a: "Attention treats its inputs as a set: permute the tokens and the outputs just permute. Adding position information (sinusoidal, learned, or rotary RoPE) lets the model use word order." },
    { level: "intermediate", q: "Encoder-only, decoder-only, encoder-decoder?", a: "Encoders (BERT) attend bidirectionally and suit understanding tasks. Decoders (GPT) use a causal mask and generate left to right. Encoder-decoders (T5, original Transformer) encode an input and decode an output with cross-attention, e.g. translation." },
    { level: "intermediate", q: "Why multiple heads?", a: "Each head attends in its own learned subspace, so different heads can track different relations (syntax, coreference, position) at once for the same cost as one wide head." },
    { level: "advanced", q: "What is a KV cache and why does it matter?", a: "During generation, keys and values of previous tokens don't change, so they're cached; each new token computes only its own query/key/value and attends to the cache. That turns per-token cost from O(n²) to O(n) but makes memory grow with context length." },
  ],
});
