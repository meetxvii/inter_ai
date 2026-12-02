import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "lstm-gru",
  title: "LSTM & GRU",
  family: "deep-architectures",
  summary: "Recurrent cells with learned gates that decide what to write, keep and read, so information (and gradients) can survive many time steps.",
  tags: ["LSTM", "GRU", "gates", "cell state", "long-range dependencies", "sequence modeling"],
  prereqs: ["rnn"],
  related: ["rnn", "attention", "transformer"],
  task: "sequence",
  compute: "live",
  status: "rough",
  scenes: [{ id: "ConveyorBelt", title: "The cell state as a conveyor belt, with gates" }],
  cheatsheet: {
    time: { train: "$O(T \\cdot 4d^2)$ (LSTM), $O(T\\cdot 3d^2)$ (GRU)", predict: "$O(d^2)$ per step" },
    space: "4× (LSTM) or 3× (GRU) a vanilla RNN's weights",
    equations: [
      "$f_t = \\sigma(W_f[h_{t-1}, x_t] + b_f)$, $i_t = \\sigma(\\cdot)$, $o_t = \\sigma(\\cdot)$, $g_t = \\tanh(\\cdot)$",
      "$c_t = f_t \\odot c_{t-1} + i_t \\odot g_t$, $h_t = o_t \\odot \\tanh(c_t)$",
      "GRU: $h_t = (1 - z_t)\\odot h_{t-1} + z_t \\odot \\tilde h_t$",
      "$\\partial c_t / \\partial c_{t-1} = f_t$ (no repeated weight multiplication)",
    ],
    hyperparams: [
      { name: "Forget-gate bias", effect: "Initialise to 1 or more so the cell remembers by default; longer memories need larger values (σ(1) ≈ 0.73 per step still leaks)." },
      { name: "Hidden size / layers", effect: "Capacity; stacked LSTMs with dropout between layers are common." },
      { name: "Bidirectional", effect: "Read the sequence both ways when the whole input is available (tagging, not generation)." },
    ],
    assumptions: ["Sequential data; dependencies up to hundreds of steps"],
    failureModes: ["Still sequential and slow to train on long sequences", "Very long dependencies (thousands of steps) still degrade", "Many parameters per unit"],
    useWhen: ["Streaming and on-device sequence models", "Time series and speech where Transformers are overkill"],
    avoidWhen: ["Large-scale language tasks (Transformers)", "Very long contexts"],
  },
  interview: [
    { level: "basic", q: "What do the LSTM's gates do?", a: "The forget gate decides how much of the old cell state to keep, the input gate how much of the new candidate to write, and the output gate how much of the cell to expose as the hidden state." },
    { level: "intermediate", q: "Why does the LSTM avoid vanishing gradients?", a: "The cell state is updated additively: c_t = f·c_{t−1} + i·g. Its gradient back one step is just f_t, not a product with a weight matrix and squashing derivative. When f ≈ 1 the gradient passes through many steps almost unchanged (the 'constant error carousel')." },
    { level: "intermediate", q: "LSTM vs GRU?", a: "The GRU merges forget and input into one update gate and drops the separate cell state, so it has fewer parameters and is often as accurate. LSTMs can be slightly better on tasks needing very precise memory control." },
    { level: "intermediate", q: "Why initialise the forget-gate bias to 1?", a: "With bias 0 the forget gate starts at 0.5, halving the memory every step before any learning happens. Bias 1 (or more) starts the cell remembering, so long dependencies can be learned at all." },
    { level: "advanced", q: "Are LSTMs obsolete?", a: "For large-scale language modelling, Transformers dominate because they train in parallel and connect distant tokens directly. LSTMs remain useful for streaming, low-latency and small on-device models, and linear-recurrent/state-space models revive the recurrent idea for long contexts." },
  ],
});
