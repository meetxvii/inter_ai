import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "logistic-regression",
  title: "Logistic Regression",
  family: "classic-ml",
  summary: "A linear score squashed through a sigmoid into a probability, trained by minimising cross-entropy.",
  tags: ["classification", "sigmoid", "cross-entropy", "log-odds", "gradient descent", "linear model"],
  prereqs: ["linear-regression"],
  related: ["perceptron", "svm", "naive-bayes", "mlp-backprop", "loss-functions"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "SigmoidBoundary", title: "From score to probability: the sigmoid and the 0.5 boundary" }],
  cheatsheet: {
    time: { train: "$O(nd)$ per gradient step", predict: "$O(d)$ per sample" },
    space: "$O(d)$ weights",
    equations: [
      "$p(y=1\\mid x) = \\sigma(w^\\top x + b)$, $\\sigma(z) = \\frac{1}{1+e^{-z}}$",
      "$L = -\\frac{1}{n}\\sum_i \\big[y_i\\log p_i + (1-y_i)\\log(1-p_i)\\big]$",
      "$\\nabla_w L = \\frac{1}{n} X^\\top (p - y)$",
      "$\\log\\frac{p}{1-p} = w^\\top x + b$ (log-odds are linear)",
    ],
    hyperparams: [
      { name: "Regularisation $C = 1/\\lambda$", effect: "Smaller $C$ shrinks weights: smoother, less confident, less overfit." },
      { name: "Penalty", effect: "L2 by default; L1 for sparse weights (feature selection)." },
      { name: "Threshold", effect: "0.5 by default; move it to trade precision against recall." },
      { name: "Class weights", effect: "Up-weight the rare class on imbalanced data." },
    ],
    assumptions: [
      "Log-odds are linear in the features (add features for curves)",
      "Samples are independent",
      "Little multicollinearity, if you want to read the coefficients",
    ],
    failureModes: [
      "Perfectly separable data: weights grow without bound unless regularised",
      "Non-linear boundaries without engineered features",
      "Unscaled features slow gradient descent and distort L2",
    ],
    useWhen: ["You need calibrated probabilities and a fast, explainable baseline", "Features are roughly additive in log-odds"],
    avoidWhen: ["Strong interactions you can't engineer", "Raw images, audio or text without learned features"],
  },
  interview: [
    {
      level: "basic",
      q: "Why is it called regression if it classifies?",
      a: "It regresses the log-odds $\\log\\frac{p}{1-p}$ linearly on the features. Classification only appears when you threshold the resulting probability.",
    },
    {
      level: "basic",
      q: "Why use cross-entropy instead of mean squared error?",
      a: "With a sigmoid, MSE is non-convex and its gradient vanishes when the model is confidently wrong. Cross-entropy is the negative log-likelihood of a Bernoulli model: convex, with gradient $p - y$ that stays large exactly when the model is badly wrong.",
    },
    {
      level: "intermediate",
      q: "How do you interpret a coefficient?",
      a: "Holding other features fixed, increasing feature $j$ by one unit multiplies the odds by $e^{w_j}$. So $w_j = 0.7$ roughly doubles the odds.",
    },
    {
      level: "intermediate",
      q: "What happens on perfectly separable data?",
      a: "The loss keeps falling as the weights grow, because sharper sigmoids fit the labels better, so unregularised weights diverge to infinity. L2 regularisation or early stopping keeps them finite.",
    },
    {
      level: "intermediate",
      q: "Is the decision boundary always linear?",
      a: "In the input features, yes: it is the hyperplane $w^\\top x + b = 0$. Add polynomial or interaction features and the boundary curves in the original space while the model stays linear in its weights. Try Quadratic features on Circles.",
    },
    {
      level: "advanced",
      q: "How does logistic regression extend to multiple classes?",
      a: "Either one-vs-rest (one binary model per class) or multinomial (softmax) regression, which outputs a probability for every class and trains with categorical cross-entropy.",
    },
    {
      level: "advanced",
      q: "How would you choose the classification threshold?",
      a: "From the cost of errors, not by default. Plot precision-recall or ROC on validation data and pick the threshold that meets the business constraint, e.g. recall ≥ 95%. Check calibration too if the probabilities themselves are used.",
    },
  ],
});
