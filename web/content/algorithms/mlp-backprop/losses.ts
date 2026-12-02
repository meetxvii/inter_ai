import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Backprop starts from $\\partial L / \\partial \\hat y$, so the loss decides the very first error signal that flows back through every layer. Paired with the right output activation the signal is simply $\\hat y - y$; paired with the wrong one it can vanish exactly when the network is most wrong.",
  tryThis:
    "On clean **Moons** every loss reaches similar accuracy, but only log loss also wins the **Log loss** column: its probabilities are the honest ones. Then plant 6 outliers and see which boundaries carve a pocket around them.",
  groups: [
    {
      title: "Output layer + loss pairings",
      kind: "objective",
      blurb: "Each pairing is listed with the gradient it sends into the last layer's pre-activation $z$.",
      entries: [
        {
          id: "sigmoid-bce",
          name: "Sigmoid + binary cross-entropy",
          formula: "$L = -[y\\log\\sigma(z) + (1-y)\\log(1-\\sigma(z))],\\ \\ \\partial L/\\partial z = \\sigma(z) - y$",
          what: "The standard binary pairing. The sigmoid's derivative cancels against the log, leaving a clean error signal.",
          pros: ["Gradient never vanishes while the prediction is wrong", "Probabilistic outputs", "Use the fused `BCEWithLogitsLoss` for numerical stability"],
          cons: ["Pushes logits to $\\pm\\infty$ on separable data (overconfidence)", "Sensitive to label noise"],
          standard: true,
        },
        {
          id: "softmax-ce",
          name: "Softmax + cross-entropy",
          formula: "$L = -\\log \\operatorname{softmax}(z)_y,\\ \\ \\partial L/\\partial z = p - \\text{onehot}(y)$",
          what: "Multiclass generalisation; the same clean $p - y$ gradient. Libraries fuse softmax and log for stability (`CrossEntropyLoss` takes raw logits).",
          pros: ["Clean gradients for any number of classes", "Max-likelihood for a categorical output"],
          cons: ["Applying softmax twice (model + loss) is a classic bug", "Overconfident without label smoothing"],
        },
        {
          id: "sigmoid-mse",
          name: "Sigmoid + MSE (Brier)",
          formula: "$L = (\\sigma(z) - y)^2,\\ \\ \\partial L/\\partial z = 2(\\sigma - y)\\,\\sigma(1-\\sigma)$",
          what: "Squared error after a squashing output. The extra $\\sigma(1-\\sigma)$ factor goes to zero when the unit saturates, even if the answer is wrong.",
          pros: ["Bounded, so robust to outliers", "Proper scoring rule"],
          cons: ["Vanishing gradient when confidently wrong: plain SGD stalls (Adam's per-parameter rescaling hides much of this)", "Non-convex even for a single layer"],
        },
        {
          id: "linear-mse",
          name: "Linear output + MSE",
          formula: "$L = (z - y)^2,\\ \\ \\partial L/\\partial z = 2(z - y)$",
          what: "The regression pairing. Same clean error signal as sigmoid + BCE, for real-valued targets.",
          pros: ["Simple, smooth, max-likelihood under Gaussian noise"],
          cons: ["Outliers produce huge gradients (use Huber or clip)", "Wrong choice for classification targets"],
        },
        {
          id: "hinge-mlp",
          name: "Linear output + hinge",
          formula: "$L = \\max(0, 1 - y z),\\ \\ \\partial L/\\partial z = -y\\,\\mathbb{1}[yz < 1]$",
          what: "A margin loss on the raw score: an SVM head on learned features.",
          pros: ["Stops pushing once the margin is met, so less overconfidence", "Robust to outliers"],
          cons: ["Zero gradient for well-classified points can leave features under-trained", "No probabilities"],
        },
      ],
    },
    {
      title: "Metrics to watch while training",
      kind: "metric",
      entries: [
        {
          id: "train-val-loss",
          name: "Training vs validation loss",
          formula: "$\\bar L_{\\text{train}}(t)$ vs $\\bar L_{\\text{val}}(t)$",
          what: "The learning curve. A gap that keeps widening means overfitting; both flat and high means underfitting or a dead network.",
          pros: ["Earliest signal for overfitting, bad learning rates and bugs", "Drives early stopping"],
          cons: ["Loss can keep improving while accuracy has plateaued (or vice versa)", "Noisy with small batches: smooth it"],
          standard: true,
        },
        {
          id: "accuracy-mlp",
          name: "Accuracy",
          formula: "$\\frac1n\\sum_i \\mathbb{1}[\\arg\\max_k p_{ik} = y_i]$",
          what: "The headline number for classification, at the default argmax / 0.5 threshold.",
          pros: ["Easy to interpret", "What most benchmarks report"],
          cons: ["Plateaus while the loss still improves (confidence keeps growing)", "Hides imbalance"],
        },
        {
          id: "initial-loss",
          name: "Loss at initialisation",
          formula: "$\\approx \\log K$ for $K$-class cross-entropy",
          what: "A freshly initialised classifier should predict near-uniform probabilities, so its loss should be about $\\log K$ (0.693 for binary). Much higher means the init or the output layer is wrong.",
          pros: ["Free sanity check before any training", "Catches double-softmax and scaling bugs"],
          cons: ["Only checks the very start", "Assumes balanced classes"],
        },
        {
          id: "gradient-norm",
          name: "Gradient norm per layer",
          formula: "$\\lVert \\partial L / \\partial W^{(l)} \\rVert$",
          what: "Diagnostic for vanishing or exploding gradients: early layers getting gradients orders of magnitude smaller than late ones won't learn.",
          pros: ["Pinpoints which layer is stuck", "Tells you when to clip"],
          cons: ["Not a quality metric", "Needs logging per layer"],
        },
      ],
    },
  ],
});
