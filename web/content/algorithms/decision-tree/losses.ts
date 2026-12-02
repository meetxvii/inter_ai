import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "A decision tree has no global loss that it minimises by gradient descent. It grows greedily: at each node it picks the split that most reduces an **impurity** measure, weighted by child size. The impurity is the tree's loss function, and it decides which splits look worth making.",
  tryThis:
    "Pick **XOR** and raise **Max depth** to 10: Gini and entropy carve out the four quadrants (about 88% test accuracy), but misclassification stops at 3 leaves, because no single axis split changes the majority label in either child. Then set **Min samples per leaf** to 1 and compare **Train acc** with **Test acc**.",
  groups: [
    {
      title: "Split criteria (impurity)",
      kind: "objective",
      blurb: "For a node with class-1 fraction $p$. A split's gain is $I(\\text{parent}) - \\sum_c \\frac{n_c}{n} I(c)$.",
      entries: [
        {
          id: "gini",
          name: "Gini impurity",
          formula: "$1 - \\sum_k p_k^2 \;=\; 2p(1-p)$ for two classes",
          what: "The chance of mislabelling a random point if you labelled it at random according to the node's class mix. CART's default.",
          pros: ["Strictly concave, so any split that purifies children has positive gain", "Cheap: no logarithms"],
          cons: ["Slightly favours isolating the largest class in its own branch", "Like entropy, biased toward features with many possible split points"],
          standard: true,
        },
        {
          id: "entropy",
          name: "Entropy (information gain)",
          formula: "$-\\sum_k p_k \\log_2 p_k$",
          what: "The bits needed to encode a label in the node; the gain is the mutual information between the split and the label. Used by ID3 and C4.5.",
          pros: ["Information-theoretic meaning", "Slightly more balanced splits than Gini"],
          cons: ["Logarithms make it a bit slower", "In practice gives nearly the same trees as Gini"],
        },
        {
          id: "misclassification",
          name: "Misclassification error",
          formula: "$1 - \\max_k p_k$",
          what: "The error rate if the node predicts its majority class. It sounds like the right objective, but it is piecewise linear, so many purifying splits show zero gain.",
          pros: ["Matches what you finally care about (accuracy)", "Good for **pruning** decisions"],
          cons: ["Not strictly concave: misses splits that help only later", "Ties are common, so growth stalls early"],
          useWhen: "pruning a grown tree, not growing it.",
        },
        {
          id: "variance-reduction",
          name: "Variance reduction (regression trees)",
          formula: "$\\frac1{n}\\sum_{i \\in \\text{node}} (y_i - \\bar y)^2$",
          what: "For regression, the impurity is the node's MSE around its mean, and each leaf predicts that mean. Swap in MAE and leaves predict medians instead.",
          pros: ["Fast incremental updates (running sums)", "Matches the MSE metric"],
          cons: ["Outliers attract splits", "MAE criterion is far slower to compute"],
        },
        {
          id: "cost-complexity",
          name: "Cost-complexity pruning",
          formula: "$R_\\alpha(T) = R(T) + \\alpha\\,|\\text{leaves}(T)|$",
          what: "After growing, prune back subtrees whose error reduction doesn't pay for their leaves. $\\alpha$ is chosen by cross-validation (`ccp_alpha`).",
          pros: ["Principled control of overfitting", "Looks at whole subtrees, avoiding greedy early stopping's short-sightedness"],
          cons: ["Needs a full tree first", "One more hyperparameter to cross-validate"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "train-vs-test-acc",
          name: "Train vs test accuracy",
          formula: "$\\text{acc}_{\\text{train}} - \\text{acc}_{\\text{test}}$",
          what: "An unpruned tree reaches 100% training accuracy on noisy data, so the gap to test accuracy is the clearest overfitting signal.",
          pros: ["Shows overfitting directly", "Guides max depth and min leaf size"],
          cons: ["Needs a held-out set or cross-validation", "Accuracy alone hides imbalance"],
          standard: true,
        },
        {
          id: "leaves",
          name: "Number of leaves / depth",
          formula: "$|\\text{leaves}(T)|$",
          what: "Model complexity and interpretability. A tree with 200 leaves is no longer readable.",
          pros: ["Proxy for capacity and for how readable the tree is", "Drives pruning"],
          cons: ["Not a quality metric on its own"],
        },
        {
          id: "log-loss-tree",
          name: "Log loss of leaf probabilities",
          formula: "$-\\frac1n\\sum_i \\log \\hat p_{y_i}$,  $\\hat p = \\frac{n_1 + 1}{n + 2}$ (Laplace)",
          what: "Leaves predict class frequencies, so deep trees output 0 or 1 and pay huge log loss for every mistake. Smoothing leaf counts or averaging many trees fixes this.",
          pros: ["Exposes overconfident, uncalibrated leaves", "Needed whenever the tree's probabilities are used"],
          cons: ["Raw pure leaves give infinite loss without smoothing"],
        },
        {
          id: "brier-tree",
          name: "Brier score",
          formula: "$\\frac1n\\sum_i (\\hat p_i - y_i)^2$",
          what: "Bounded alternative to log loss for judging leaf probabilities.",
          pros: ["Bounded, so a few pure-leaf mistakes don't explode it", "Proper scoring rule"],
          cons: ["Less sensitive to confident mistakes than log loss"],
        },
      ],
    },
  ],
});
