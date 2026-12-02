import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "naive-bayes",
  title: "Naive Bayes",
  family: "classic-ml",
  summary: "Apply Bayes’ rule with one bold shortcut: assume every feature is independent given the class.",
  tags: ["classification", "probabilistic", "generative", "Bayes rule", "text classification", "Gaussian"],
  prereqs: [],
  related: ["logistic-regression", "knn", "decision-tree"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "BayesRule", title: "Bayes’ rule with two bumps: prior × likelihood, then normalise" }],
  cheatsheet: {
    time: { train: "$O(nd)$: one pass of counting", predict: "$O(cd)$ for $c$ classes" },
    space: "$O(cd)$ parameters",
    equations: [
      "$P(c\\mid x) \\propto P(c)\\prod_j P(x_j\\mid c)$",
      "Gaussian: $P(x_j\\mid c) = \\mathcal N(x_j;\\ \\mu_{cj}, \\sigma^2_{cj})$",
      "Laplace: $P(w\\mid c) = \\frac{\\text{count}(w,c) + \\alpha}{\\text{count}(c) + \\alpha V}$",
      "Predict with $\\arg\\max_c \\big[\\log P(c) + \\sum_j \\log P(x_j\\mid c)\\big]$",
    ],
    hyperparams: [
      { name: "Smoothing $\\alpha$ / var_smoothing", effect: "Stops unseen words or tiny variances from producing zero or infinite probabilities." },
      { name: "Variant", effect: "Gaussian for continuous features, multinomial for counts, Bernoulli for binary presence." },
      { name: "Priors", effect: "Estimated from class frequencies by default; override them for known base rates." },
    ],
    assumptions: ["Features are conditionally independent given the class", "Each feature follows the chosen distribution (e.g. Gaussian)"],
    failureModes: [
      "Correlated features are double-counted, so probabilities become overconfident",
      "A category unseen in training zeroes the product (without smoothing)",
      "Boundaries are at most quadratic (Gaussian), so curved shapes like moons are missed",
    ],
    useWhen: ["Text classification (spam, topics) as a fast, strong baseline", "Very little training data", "You need training and prediction in microseconds"],
    avoidWhen: ["Features are strongly correlated and you need good probabilities", "Complex interactions drive the label"],
  },
  interview: [
    {
      level: "basic",
      q: "What is 'naive' about Naive Bayes?",
      a: "It assumes the features are independent of each other once you know the class, so the joint likelihood factorises into a product of one-dimensional terms. That's rarely true, but it makes the model tiny and data-efficient.",
    },
    {
      level: "basic",
      q: "Why compute in log space?",
      a: "Multiplying hundreds of small probabilities underflows to zero in floating point. Summing log-probabilities is stable, and the argmax doesn't change.",
    },
    {
      level: "intermediate",
      q: "What is the zero-frequency problem and how do you fix it?",
      a: "If a word never appeared with a class in training, its estimated probability is 0 and wipes out the whole product. Laplace (add-α) smoothing adds a pseudo-count to every feature so nothing is exactly zero.",
    },
    {
      level: "intermediate",
      q: "Why does Naive Bayes classify well even when its independence assumption is wrong?",
      a: "Classification only needs the right class to have the highest score, not accurate probabilities. Errors from correlated features often push all classes the same way. The probabilities themselves are usually overconfident, so calibrate them if you need them.",
    },
    {
      level: "intermediate",
      q: "Generative vs discriminative: how does Naive Bayes compare to logistic regression?",
      a: "Naive Bayes models $P(x\\mid c)P(c)$ and derives $P(c\\mid x)$; logistic regression models $P(c\\mid x)$ directly. NB converges faster with little data; logistic regression usually wins with more data because it doesn't rely on the independence assumption.",
    },
    {
      level: "advanced",
      q: "When is the Gaussian Naive Bayes boundary linear?",
      a: "When each feature's variance is shared across classes. The quadratic terms in the log-likelihood ratio then cancel, leaving a linear function. With per-class variances the boundary is quadratic. Toggle 'Shared' in the playground.",
    },
  ],
});
