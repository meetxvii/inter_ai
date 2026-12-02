import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Each tree in a forest is grown with the usual impurity criterion (Gini or entropy for classification, variance for regression). The forest's own loss shows up in evaluation: averaging many decorrelated trees lowers variance, and the **out-of-bag** points give a free validation estimate while you train.",
  tryThis:
    "Watch the **OOB error** curve track the **test error** as trees are added: you get a validation estimate without a held-out set. Then open **Metrics** and compare the single tree's calibration curve with the forest's: averaging turns 0/1 leaves into graded probabilities.",
  groups: [
    {
      title: "Per-tree criteria",
      kind: "objective",
      blurb: "Each tree greedily reduces impurity on its bootstrap sample, considering a random subset of features at each split.",
      entries: [
        {
          id: "gini-rf",
          name: "Gini impurity",
          formula: "$1 - \\sum_k p_k^2$",
          what: "Default in scikit-learn's `RandomForestClassifier`. Also the basis of the mean-decrease-in-impurity feature importance.",
          pros: ["Fast", "Strictly concave, so it rewards any purifying split"],
          cons: ["Impurity-based importance is biased toward high-cardinality features (prefer permutation importance)"],
          standard: true,
        },
        {
          id: "entropy-rf",
          name: "Entropy / log loss criterion",
          formula: "$-\\sum_k p_k \\log p_k$",
          what: "Information gain. In a forest the choice between Gini and entropy rarely matters: averaging swamps the difference.",
          pros: ["Information-theoretic meaning", "Sometimes slightly better probability estimates"],
          cons: ["Slower (logarithms)"],
        },
        {
          id: "mse-rf",
          name: "Squared error (regression forests)",
          formula: "$\\frac1n\\sum_i (y_i - \\bar y_{\\text{leaf}})^2$",
          what: "Variance reduction per split; the forest predicts the average of leaf means. `criterion='absolute_error'` gives median leaves instead.",
          pros: ["Fast running-sum updates", "Averaging makes it fairly robust even though one tree isn't"],
          cons: ["Can't extrapolate beyond the training targets' range"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "oob-error",
          name: "Out-of-bag error",
          formula: "$\\frac1n\\sum_i \\mathbb{1}\\big[\\hat y^{\\text{OOB}}_i \\ne y_i\\big]$",
          what: "Each bootstrap sample leaves out about $1/e \\approx 37\\%$ of the points. Predicting each point with only the trees that never saw it gives a nearly unbiased estimate of test error.",
          pros: ["Free validation: no held-out set or cross-validation needed", "Available while trees are being added"],
          cons: ["Slightly pessimistic (each point is scored by only ~37% of the trees)", "Unavailable without bootstrapping"],
          standard: true,
        },
        {
          id: "test-error-rf",
          name: "Test error vs number of trees",
          formula: "$\\text{err}(B)$ for $B = 1, 2, \\dots$",
          what: "Error falls quickly and then flattens; adding trees doesn't overfit, it only stops helping. The plateau tells you how many trees are enough.",
          pros: ["Chooses the forest size", "Shows the variance reduction directly"],
          cons: ["Needs held-out data (or use OOB)"],
        },
        {
          id: "proba-metrics-rf",
          name: "Log loss, Brier, calibration",
          formula: "$\\hat p(x) = \\frac1B \\sum_b \\hat p_b(x)$",
          what: "Forest probabilities are vote averages. They're better than a single tree's 0/1 leaves but tend to be under-confident near 0 and 1, because a few trees always disagree.",
          pros: ["Judge the probabilities, not just the votes"],
          cons: ["Forests usually need recalibration if probabilities matter"],
        },
        {
          id: "permutation-importance",
          name: "Permutation importance",
          formula: "$\\text{score} - \\text{score}_{\\text{feature } j \\text{ shuffled}}$",
          what: "The drop in a metric when one feature's values are shuffled. A model-agnostic alternative to impurity importance.",
          pros: ["Unbiased toward high-cardinality features", "Measured with the metric you care about"],
          cons: ["Correlated features share (and hide) importance", "Costs one evaluation per feature"],
        },
      ],
    },
  ],
});
