import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "linear-regression",
  title: "Linear Regression",
  family: "classic-ml",
  summary: "Predict a number as a weighted sum of the features, choosing the weights that minimise the squared error.",
  tags: ["regression", "least squares", "gradient descent", "normal equation", "ridge", "lasso"],
  prereqs: [],
  related: ["logistic-regression", "gradient-boosting", "regularization", "optimizers"],
  task: "regression-1d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "LeastSquares", title: "Least squares: the line settles where the squared residuals are smallest" }],
  cheatsheet: {
    time: { train: "Normal equation $O(nd^2 + d^3)$; gradient descent $O(nd)$ per step", predict: "$O(d)$ per sample" },
    space: "$O(d)$ weights ($O(d^2)$ for the normal equation)",
    equations: [
      "$\\hat y = w^\\top x + b$",
      "$L = \\frac{1}{n}\\sum_i (\\hat y_i - y_i)^2$",
      "$\\nabla_w L = \\frac{2}{n} X^\\top (Xw - y)$",
      "$w^* = (X^\\top X)^{-1} X^\\top y$",
      "Ridge: $w^* = (X^\\top X + \\lambda I)^{-1} X^\\top y$",
    ],
    hyperparams: [
      { name: "Learning rate", effect: "Only for gradient descent. Too high diverges; feature scaling makes one rate fit all weights." },
      { name: "Regularisation $\\lambda$", effect: "Ridge (L2) shrinks weights; lasso (L1) zeroes some, selecting features." },
      { name: "Features", effect: "Polynomial or interaction terms make it non-linear in $x$ while staying linear in $w$." },
    ],
    assumptions: [
      "The relationship is linear in the parameters",
      "Errors are independent, with constant variance (homoscedastic)",
      "Features aren't perfectly collinear",
      "For confidence intervals: errors are roughly normal",
    ],
    failureModes: [
      "Outliers pull the squared-error fit hard",
      "Collinear features give huge, unstable weights",
      "Unscaled features make gradient descent zig-zag",
      "Non-linear relationships are underfit",
    ],
    useWhen: ["You need a fast, interpretable baseline", "Effects are roughly additive", "You need coefficients you can explain"],
    avoidWhen: ["The target is a class (use logistic regression)", "Strong interactions or non-linearities you can't engineer as features"],
  },
  interview: [
    {
      level: "basic",
      q: "What does ordinary least squares minimise, and why squares?",
      a: "The sum of squared residuals. Squaring makes the loss smooth and convex with a closed-form minimum, and it is the maximum-likelihood estimate when errors are Gaussian. The price is sensitivity to outliers.",
    },
    {
      level: "basic",
      q: "Normal equation or gradient descent: when do you use which?",
      a: "The normal equation $w^* = (X^\\top X)^{-1}X^\\top y$ is exact but costs $O(d^3)$ and needs the data in memory, so it suits small $d$. Gradient descent scales to many features and streaming data, and extends to models without a closed form.",
    },
    {
      level: "intermediate",
      q: "Why does feature scaling matter for gradient descent but not for the normal equation?",
      a: "Different scales stretch the loss bowl into a long ellipse, so one learning rate is too big along one axis and too small along another, and descent zig-zags. The normal equation solves the system exactly whatever the scale.",
    },
    {
      level: "intermediate",
      q: "What is multicollinearity and why is it a problem?",
      a: "Features that are nearly linear combinations of each other make $X^\\top X$ close to singular. The weights become huge and flip sign with tiny data changes, even though predictions stay fine. Ridge regularisation or dropping features fixes it.",
    },
    {
      level: "intermediate",
      q: "Ridge vs lasso?",
      a: "Ridge adds $\\lambda\\|w\\|_2^2$ and shrinks all weights smoothly; it has a closed form. Lasso adds $\\lambda\\|w\\|_1$, whose corners push some weights exactly to zero, so it also selects features.",
    },
    {
      level: "intermediate",
      q: "What does $R^2$ measure, and how can it mislead?",
      a: "The fraction of the target's variance the model explains: $1 - SS_{res}/SS_{tot}$. It never decreases when you add features, even useless ones, so compare models with adjusted $R^2$ or held-out error instead.",
    },
    {
      level: "advanced",
      q: "How would you make linear regression robust to outliers?",
      a: "Use a loss that grows linearly for large residuals: Huber or absolute error. Or RANSAC, which fits on inlier subsets. You can also cap or transform the target. In the playground, switch to Huber on the outlier dataset and watch the slope recover.",
    },
  ],
});
