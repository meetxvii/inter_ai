import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "loss-functions",
  title: "Loss Functions",
  family: "nn-fundamentals",
  summary: "The number training minimises: it decides which mistakes hurt most, and so what the model ends up predicting.",
  tags: ["MSE", "MAE", "Huber", "cross-entropy", "hinge", "focal loss", "robustness"],
  prereqs: ["linear-regression", "logistic-regression"],
  related: ["mlp-backprop", "svm", "optimizers"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [{ id: "OutlierPull", title: "How hard each loss pulls toward one far-off point" }],
  cheatsheet: {
    time: { train: "$O(n)$ per evaluation", predict: "n/a" },
    space: "$O(1)$",
    equations: [
      "MSE $r^2$ (→ mean), MAE $|r|$ (→ median)",
      "Huber: $\\tfrac12 r^2$ if $|r|\\le\\delta$, else $\\delta(|r| - \\tfrac\\delta2)$",
      "Cross-entropy $-\\sum_k y_k \\log p_k$",
      "Hinge $\\max(0, 1 - m)$, logistic $\\log(1 + e^{-m})$, $m = y f(x)$",
      "Focal $-(1-p_t)^\\gamma \\log p_t$",
    ],
    hyperparams: [
      { name: "Huber δ", effect: "Residual size where the loss switches from quadratic to linear." },
      { name: "Focal γ", effect: "How strongly easy, well-classified examples are down-weighted (γ = 2 is common)." },
      { name: "Class weights / label smoothing", effect: "Rebalance rare classes; soften one-hot targets to reduce overconfidence." },
    ],
    assumptions: ["The loss matches the output activation (sigmoid ↔ BCE, softmax ↔ CE, linear ↔ MSE/Huber)"],
    failureModes: ["MSE is dragged by outliers", "MAE has a constant-size gradient, so training jitters near the optimum", "MSE with a sigmoid output: gradients vanish when confidently wrong"],
    useWhen: ["MSE: Gaussian-ish noise", "MAE / Huber: heavy tails and outliers", "Cross-entropy: classification", "Focal: extreme class imbalance (detection)"],
    avoidWhen: ["Optimising a metric you can't differentiate directly (accuracy, F1): use a surrogate"],
  },
  interview: [
    { level: "basic", q: "MSE vs MAE?", a: "MSE squares errors, so big errors dominate and the best constant is the mean; it's smooth everywhere. MAE weighs all errors linearly and gives the median, so it's robust to outliers but has a kink at zero and constant-size gradients." },
    { level: "basic", q: "Why use cross-entropy rather than MSE for classification?", a: "Cross-entropy is the negative log-likelihood of the labels; with a sigmoid or softmax output its gradient is simply prediction − target, so learning stays fast when the model is confidently wrong. MSE through a sigmoid has vanishing gradients there and is non-convex." },
    { level: "intermediate", q: "What is the Huber loss for?", a: "It's quadratic for small residuals (smooth, precise near the optimum) and linear for large ones (outliers can't dominate). δ sets where it switches." },
    { level: "intermediate", q: "Hinge vs logistic loss?", a: "Both penalise small or negative margins. Hinge is exactly zero once the margin exceeds 1, which gives sparse support vectors (SVM); logistic never reaches zero and gives calibrated probabilities." },
    { level: "advanced", q: "What problem does focal loss solve?", a: "In heavily imbalanced data (dense object detection), the many easy negatives dominate the total loss. Multiplying cross-entropy by $(1 - p_t)^\\gamma$ shrinks the loss on well-classified examples so training focuses on hard ones." },
  ],
});
