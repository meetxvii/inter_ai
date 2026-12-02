import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "decision-tree",
  title: "Decision Tree",
  family: "classic-ml",
  summary: "Ask a sequence of yes/no questions about single features, each chosen to make the groups as pure as possible.",
  tags: ["classification", "regression", "CART", "Gini", "entropy", "interpretable", "non-linear"],
  prereqs: [],
  related: ["random-forest", "gradient-boosting", "knn"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "Splitting", title: "Greedy splitting: each cut makes the groups purer" }],
  cheatsheet: {
    time: { train: "$O(d\\, n \\log n)$ per level with pre-sorting; ~$O(d\\, n \\log^2 n)$ total for balanced trees", predict: "$O(\\text{depth})$" },
    space: "$O(\\text{nodes})$",
    equations: [
      "Gini: $G = 1 - \\sum_k p_k^2$",
      "Entropy: $H = -\\sum_k p_k \\log_2 p_k$",
      "Gain $= I(\\text{parent}) - \\frac{n_L}{n} I(L) - \\frac{n_R}{n} I(R)$",
      "Regression: $I = $ variance; leaf predicts the mean",
    ],
    hyperparams: [
      { name: "max_depth", effect: "The main overfitting control. Deep trees memorise noise." },
      { name: "min_samples_leaf", effect: "Forces leaves to contain several samples: smoother, more stable." },
      { name: "criterion", effect: "Gini and entropy almost always choose similar splits; Gini is slightly cheaper." },
      { name: "ccp_alpha", effect: "Cost-complexity pruning: removes branches whose gain doesn't justify their size." },
    ],
    assumptions: ["None about distributions or scale", "The boundary is well described by axis-aligned cuts"],
    failureModes: [
      "Grown to full depth it memorises the training set",
      "High variance: a small change in data can change the whole tree",
      "Diagonal boundaries need a staircase of many splits",
      "Can't extrapolate beyond the training range (regression)",
    ],
    useWhen: ["You need rules a human can read", "Mixed feature types, no scaling wanted", "As the building block of forests and boosting"],
    avoidWhen: ["You need the best accuracy from a single model (use an ensemble)", "Smooth or diagonal relationships dominate"],
  },
  interview: [
    {
      level: "basic",
      q: "How does a decision tree choose a split?",
      a: "For every feature and every threshold between sorted values, it measures how much the split reduces impurity (Gini, entropy or variance), weighted by child sizes, and greedily takes the best one. Then it repeats inside each child.",
    },
    {
      level: "basic",
      q: "Why don't trees need feature scaling?",
      a: "A split only compares one feature to a threshold. Any monotonic rescaling of that feature moves the threshold but produces exactly the same partition.",
    },
    {
      level: "intermediate",
      q: "Gini or entropy?",
      a: "Both measure impurity and peak at a 50/50 mix. They pick the same split most of the time; Gini avoids a logarithm so it's slightly faster, entropy is a bit more sensitive to small probability changes. Rarely worth tuning.",
    },
    {
      level: "intermediate",
      q: "How do you stop a tree from overfitting?",
      a: "Pre-pruning: limit max depth, require a minimum number of samples per leaf or split, or a minimum impurity decrease. Post-pruning: grow fully, then cut back branches with cost-complexity pruning chosen by validation. Or average many trees in a forest.",
    },
    {
      level: "intermediate",
      q: "Why are single trees unstable?",
      a: "Splits are chosen greedily from the top. A slightly different sample can change the root split, and everything below it changes too. That high variance is exactly what bagging (random forests) averages away.",
    },
    {
      level: "advanced",
      q: "How is feature importance computed in a tree, and what's the catch?",
      a: "Sum the impurity decrease contributed by each feature's splits, weighted by samples reaching them. It's biased toward high-cardinality and continuous features that offer many split points; permutation importance on held-out data is more reliable.",
    },
    {
      level: "advanced",
      q: "Is the greedy tree the best possible tree?",
      a: "No. Finding the optimal tree is NP-hard, so CART builds it greedily one split at a time. A split that looks useless now (like the first cut in XOR) can enable great splits later, and greedy search may miss it.",
    },
  ],
});
