import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "activation-functions",
  title: "Activation Functions",
  family: "nn-fundamentals",
  summary: "The non-linearity after each layer: what lets stacked layers bend, and what decides whether gradients survive the trip back.",
  tags: ["ReLU", "sigmoid", "tanh", "GELU", "vanishing gradients", "dying ReLU"],
  prereqs: ["mlp-backprop"],
  related: ["weight-init", "batch-norm", "resnet", "mlp-backprop"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [{ id: "VanishingProduct", title: "Multiply small slopes and the gradient disappears" }],
  cheatsheet: {
    time: { train: "$O(1)$ per unit", predict: "$O(1)$ per unit" },
    space: "$O(1)$ (forward values are cached for backprop)",
    equations: [
      "Sigmoid $\\sigma(z) = 1/(1+e^{-z})$, $\\sigma' = \\sigma(1-\\sigma) \\le 0.25$",
      "Tanh $\\tanh'(z) = 1 - \\tanh^2 z \\le 1$",
      "ReLU $\\max(0, z)$, derivative 0 or 1",
      "GELU $z\\,\\Phi(z)$; Swish/SiLU $z\\,\\sigma(z)$",
      "Gradient at layer $l$ $\\propto \\prod_{k>l} W_k^\\top \\operatorname{diag}(f'(z_k))$",
    ],
    hyperparams: [
      { name: "Choice", effect: "ReLU/GELU/SiLU for hidden layers; sigmoid, softmax or linear only at the output, to match the target." },
      { name: "Leaky slope", effect: "A small negative slope (0.01–0.2) keeps units from dying." },
    ],
    assumptions: ["Initialisation is matched to the activation (He for ReLU-family, Xavier for tanh)"],
    failureModes: ["Sigmoid/tanh saturate: gradients vanish in deep stacks", "ReLU units can die (always negative input, zero gradient)", "Unbounded activations can explode without normalisation"],
    useWhen: ["ReLU / GELU: default for hidden layers", "Sigmoid: binary output probability; softmax: multi-class output", "Tanh: bounded hidden states (classic RNNs)"],
    avoidWhen: ["Sigmoid in deep hidden layers"],
  },
  interview: [
    { level: "basic", q: "Why do networks need non-linear activations?", a: "Without them every layer is linear and the whole stack collapses to a single linear map, so depth adds nothing." },
    { level: "basic", q: "Why is ReLU so popular?", a: "Its gradient is exactly 1 for positive inputs, so it doesn't shrink signals layer after layer; it's also cheap and gives sparse activations." },
    { level: "intermediate", q: "What is a dying ReLU?", a: "A unit whose input is negative for every example outputs 0 with zero gradient, so it never updates again. Causes: big learning rates, bad init, large negative bias. Fixes: Leaky ReLU, GELU, lower learning rate, He init." },
    { level: "intermediate", q: "Why do sigmoid networks suffer from vanishing gradients?", a: "Backprop multiplies one derivative per layer, and the sigmoid's derivative is at most 0.25 (much less when saturated). Ten layers can shrink the gradient by more than a million." },
    { level: "advanced", q: "Why do Transformers use GELU rather than ReLU?", a: "GELU is smooth and lets small negative values through, weighted by how likely they are to be positive. Empirically it trains slightly better in deep pre-normalised networks, and its gradient is never exactly zero." },
  ],
});
