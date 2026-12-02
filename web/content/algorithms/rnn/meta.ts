import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "rnn",
  title: "Recurrent Neural Network",
  family: "deep-architectures",
  summary: "Process a sequence one step at a time, carrying a hidden state forward and reusing the same weights at every step.",
  tags: ["sequence modeling", "hidden state", "BPTT", "vanishing gradients", "exploding gradients", "time series"],
  prereqs: ["mlp-backprop"],
  related: ["lstm-gru", "attention", "transformer"],
  task: "sequence",
  compute: "live",
  status: "rough",
  scenes: [{ id: "Unrolled", title: "Unrolled through time: the same weights at every step" }],
  cheatsheet: {
    time: { train: "$O(T \\cdot d^2)$ per sequence, strictly sequential in T", predict: "$O(d^2)$ per step" },
    space: "$O(d^2)$ parameters; $O(T d)$ activations for BPTT",
    equations: [
      "$h_t = \\tanh(W_h h_{t-1} + W_x x_t + b)$, $y_t = W_y h_t$",
      "$\\frac{\\partial h_T}{\\partial h_t} = \\prod_{k=t+1}^{T} \\operatorname{diag}(\\tanh'(z_k))\\, W_h$",
      "Gradient clipping: $g \\leftarrow g \\cdot \\min(1, c/\\|g\\|)$",
    ],
    hyperparams: [
      { name: "Hidden size", effect: "Memory capacity; cost grows with its square." },
      { name: "Truncation length", effect: "How many steps back BPTT goes; trades memory and speed for long-range learning." },
      { name: "Clip norm", effect: "Caps exploding gradients (e.g. 1–5)." },
    ],
    assumptions: ["Sequential structure; recent inputs matter most"],
    failureModes: ["Vanishing gradients: dependencies beyond ~10–20 steps aren't learned", "Exploding gradients without clipping", "Slow: can't parallelise across time"],
    useWhen: ["Streaming, low-latency sequence processing", "Small sequence models on limited hardware"],
    avoidWhen: ["Long-range dependencies (LSTM/GRU or attention)", "Large-scale language modelling (Transformers)"],
  },
  interview: [
    { level: "basic", q: "What does 'unrolling' an RNN mean?", a: "Drawing the recurrence as a deep feed-forward network with one layer per time step, all sharing the same weights. Backpropagation through that unrolled graph is BPTT." },
    { level: "basic", q: "Why do RNNs struggle with long sequences?", a: "The gradient from step T to step t is a product of T − t Jacobians. If their scale is below 1 it vanishes exponentially, so long-range dependencies aren't learned; above 1 it explodes." },
    { level: "intermediate", q: "How do you handle exploding gradients?", a: "Gradient clipping (rescale the gradient if its norm exceeds a threshold), smaller learning rates, careful initialisation (orthogonal), gated architectures." },
    { level: "intermediate", q: "What is truncated BPTT?", a: "Backpropagate through only the last k steps of a long sequence (carrying the hidden state forward but not the gradient). Cheaper and more stable, but it can't learn dependencies longer than k." },
    { level: "advanced", q: "Why did Transformers replace RNNs for most sequence tasks?", a: "RNNs process tokens one at a time (no parallelism across time) and pass information through a long chain (vanishing gradients). Attention connects any two positions directly and trains in parallel. RNN-like state-space models (Mamba) are reviving recurrence for long contexts." },
  ],
});
