import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "random-forest",
  title: "Random Forest",
  family: "classic-ml",
  summary: "Average many deep, deliberately different decision trees, each trained on a bootstrap sample with random features.",
  tags: ["ensemble", "bagging", "bootstrap", "trees", "out-of-bag", "feature importance"],
  prereqs: ["decision-tree"],
  related: ["gradient-boosting", "decision-tree", "regularization"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "Bagging", title: "Bagging: many noisy trees, one steady vote" }],
  cheatsheet: {
    time: { train: "$O(T \\cdot d' \\, n \\log^2 n)$ for $T$ trees; trivially parallel", predict: "$O(T \\cdot \\text{depth})$" },
    space: "$O(T \\cdot \\text{nodes})$",
    equations: [
      "$\\hat p(x) = \\frac{1}{T}\\sum_{t=1}^{T} p_t(x)$",
      "$\\operatorname{Var}(\\bar f) = \\rho\\sigma^2 + \\frac{1-\\rho}{T}\\sigma^2$ (ρ = correlation between trees)",
      "Bootstrap leaves out $\\approx (1 - 1/n)^n \\approx 36.8\\%$ of rows per tree",
    ],
    hyperparams: [
      { name: "n_estimators", effect: "More trees never overfit; they just cost time. Stop when OOB error plateaus." },
      { name: "max_features", effect: "Fewer features per split → less correlated trees → lower variance. √d is the classic default." },
      { name: "max_depth / min_samples_leaf", effect: "Trees are usually grown deep; limit them for speed or very noisy data." },
      { name: "bootstrap", effect: "Sampling with replacement makes trees differ and enables OOB scoring." },
    ],
    assumptions: ["No scaling or distribution assumptions", "Enough rows that bootstrap samples differ meaningfully"],
    failureModes: [
      "Can't extrapolate beyond the training range",
      "Large memory and slower prediction with many deep trees",
      "Impurity importance is biased toward high-cardinality features",
      "Less accurate than tuned boosting on many tabular problems",
    ],
    useWhen: ["A strong tabular baseline with almost no tuning", "You want OOB validation for free", "Noisy data where a single tree overfits"],
    avoidWhen: ["Latency or memory is tight", "You need to squeeze out the last % (try gradient boosting)", "Extrapolation matters"],
  },
  interview: [
    {
      level: "basic",
      q: "How does a random forest differ from bagging plain decision trees?",
      a: "Bagging trains each tree on a bootstrap sample. A random forest also restricts every split to a random subset of features. That decorrelates the trees further, and averaging decorrelated trees cuts variance more.",
    },
    {
      level: "basic",
      q: "Why does averaging trees help?",
      a: "Deep trees have low bias but high variance. Averaging T trees with pairwise correlation ρ leaves variance $\\rho\\sigma^2 + (1-\\rho)\\sigma^2/T$: the second term vanishes as T grows, and feature subsampling shrinks ρ.",
    },
    {
      level: "intermediate",
      q: "What is out-of-bag error?",
      a: "Each bootstrap sample misses about 37% of the rows. Predicting each row using only the trees that never saw it gives a validation estimate without a separate hold-out set.",
    },
    {
      level: "intermediate",
      q: "Can adding more trees overfit?",
      a: "Not in the usual sense: more trees only make the average more stable, and error levels off. Overfitting in a forest comes from the individual trees and the data, not from T.",
    },
    {
      level: "intermediate",
      q: "Random forest or gradient boosting?",
      a: "A forest averages independent deep trees to reduce variance, and is robust with little tuning. Boosting adds shallow trees sequentially to reduce bias, and is usually more accurate when tuned, but more sensitive to hyperparameters and noise.",
    },
    {
      level: "advanced",
      q: "Why can impurity-based feature importance mislead, and what's better?",
      a: "It's computed on training data and favours features with many split points (continuous, high-cardinality), even if they're noise. Permutation importance on held-out data, or SHAP values, are more trustworthy. Correlated features also share or steal importance.",
    },
  ],
});
