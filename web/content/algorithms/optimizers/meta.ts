import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "optimizers",
  title: "Optimizers (SGD, Momentum, Adam)",
  family: "nn-fundamentals",
  summary: "Rules for turning a gradient into a step: plain descent, descent with velocity, and descent with per-parameter step sizes.",
  tags: ["SGD", "momentum", "Nesterov", "RMSProp", "Adam", "AdamW", "learning rate"],
  prereqs: ["mlp-backprop"],
  related: ["loss-functions", "batch-norm", "regularization", "linear-regression"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [{ id: "RavineRace", title: "In a narrow valley, momentum glides where plain SGD zig-zags" }],
  cheatsheet: {
    time: { train: "$O(P)$ per step for all of them", predict: "n/a" },
    space: "SGD $O(P)$; momentum $+P$; Adam $+2P$ (first and second moments)",
    equations: [
      "SGD $\\theta \\leftarrow \\theta - \\eta g$",
      "Momentum $v \\leftarrow \\beta v + g$, $\\theta \\leftarrow \\theta - \\eta v$",
      "RMSProp $s \\leftarrow \\rho s + (1-\\rho) g^2$, $\\theta \\leftarrow \\theta - \\eta g/(\\sqrt s + \\epsilon)$",
      "Adam $m \\leftarrow \\beta_1 m + (1-\\beta_1)g$, $v \\leftarrow \\beta_2 v + (1-\\beta_2)g^2$, $\\theta \\leftarrow \\theta - \\eta \\hat m/(\\sqrt{\\hat v}+\\epsilon)$",
      "Bias correction $\\hat m = m/(1-\\beta_1^t)$, $\\hat v = v/(1-\\beta_2^t)$",
    ],
    hyperparams: [
      { name: "Learning rate", effect: "Still the most important knob for every optimizer; use warm-up and decay." },
      { name: "Momentum β (0.9)", effect: "How much past direction carries over; damps zig-zag, speeds up long valleys." },
      { name: "Adam β₁, β₂, ε", effect: "Defaults 0.9, 0.999, 1e-8 rarely need changing; ε matters in low precision." },
      { name: "Weight decay", effect: "Use decoupled decay (AdamW), not L2 inside Adam's gradient." },
    ],
    assumptions: ["Gradients are informative (scaled features, sensible init)"],
    failureModes: ["SGD crawls in ill-conditioned valleys", "Momentum overshoots with a too-large learning rate", "Adam can generalise slightly worse than tuned SGD on some vision tasks"],
    useWhen: ["Adam/AdamW: default for Transformers and most new models", "SGD + momentum: well-tuned vision training"],
    avoidWhen: ["Full-batch convex problems where second-order methods (L-BFGS) converge faster"],
  },
  interview: [
    { level: "basic", q: "What problem does momentum solve?", a: "In narrow valleys the gradient points mostly across the valley, so SGD zig-zags. Momentum averages successive gradients: the across components cancel and the along-valley component accumulates, so progress speeds up." },
    { level: "basic", q: "How does Adam differ from SGD with momentum?", a: "Adam keeps a momentum-like average of gradients and also an average of squared gradients, and divides by its square root. Every parameter gets its own effective step size, so rarely-updated or small-gradient parameters still move." },
    { level: "intermediate", q: "Why does Adam need bias correction?", a: "Its moving averages start at zero, so early estimates are biased toward zero. Dividing by $1 - \\beta^t$ corrects that, which matters most in the first few hundred steps." },
    { level: "intermediate", q: "AdamW vs Adam with L2 regularisation?", a: "With L2 inside the gradient, the decay gets rescaled by Adam's per-parameter denominator, so heavily-updated weights are barely regularised. AdamW applies weight decay directly to the weights, decoupled from the adaptive step, which works as intended." },
    { level: "advanced", q: "Why use learning-rate warm-up?", a: "Early on, Adam's variance estimates are noisy and large updates can push the model into a bad region (especially Transformers with layer norm). Ramping the learning rate up over the first few thousand steps stabilises training." },
  ],
});
