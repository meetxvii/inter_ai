import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "gradient-boosting",
  title: "Gradient Boosting",
  family: "classic-ml",
  summary: "Add small trees one at a time, each fitted to the errors the ensemble still makes, and scale each one down before adding it.",
  tags: ["ensemble", "boosting", "trees", "XGBoost", "LightGBM", "residuals", "tabular"],
  prereqs: ["decision-tree", "linear-regression"],
  related: ["random-forest", "decision-tree", "optimizers"],
  task: "regression-1d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "FitResiduals", title: "Fit the residuals, add a little, repeat" }],
  cheatsheet: {
    time: { train: "$O(M \\cdot d\\, n \\log n)$ for $M$ sequential trees (histogram methods ~$O(M \\cdot nd)$)", predict: "$O(M \\cdot \\text{depth})$" },
    space: "$O(M \\cdot 2^{\\text{depth}})$",
    equations: [
      "$F_0(x) = \\arg\\min_c \\sum_i L(y_i, c)$ (the mean for squared error)",
      "$r_{im} = -\\left[\\frac{\\partial L(y_i, F(x_i))}{\\partial F(x_i)}\\right]_{F = F_{m-1}}$",
      "$F_m(x) = F_{m-1}(x) + \\eta\\, h_m(x)$, with $h_m$ fit to $r_{\\cdot m}$",
      "Squared error: $r_i = y_i - F_{m-1}(x_i)$, the plain residual",
    ],
    hyperparams: [
      { name: "learning_rate η", effect: "Smaller steps need more trees but generalise better. Tune together with the number of trees." },
      { name: "n_estimators", effect: "Too many overfits (unlike forests). Use early stopping on a validation set." },
      { name: "max_depth / num_leaves", effect: "Shallow trees (depth 3–6) capture interactions without overfitting fast." },
      { name: "subsample", effect: "Fit each tree on a random fraction of rows: regularises and speeds things up." },
    ],
    assumptions: ["No scaling or distribution assumptions", "A differentiable loss"],
    failureModes: [
      "Overfits with too many trees or too high a learning rate",
      "Sensitive to label noise and outliers (with squared error)",
      "Sequential training is harder to parallelise than forests",
      "Can't extrapolate beyond the training range",
    ],
    useWhen: ["Tabular data where accuracy matters most (XGBoost, LightGBM, CatBoost)", "Mixed feature types and missing values"],
    avoidWhen: ["Images, audio, text without features (use deep learning)", "No time to tune or validate"],
  },
  interview: [
    {
      level: "basic",
      q: "Boosting vs bagging?",
      a: "Bagging trains independent models in parallel on resampled data and averages them, reducing variance. Boosting trains models sequentially, each correcting the errors of the ensemble so far, mainly reducing bias.",
    },
    {
      level: "basic",
      q: "Why is it called gradient boosting?",
      a: "Each new tree fits the negative gradient of the loss with respect to the current predictions. It's gradient descent in function space. For squared error the negative gradient is just the residual $y - F(x)$.",
    },
    {
      level: "intermediate",
      q: "How do the learning rate and the number of trees interact?",
      a: "Shrinking each tree by η means you need roughly proportionally more trees for the same fit. Small η with many trees, plus early stopping, almost always generalises better than large η with few.",
    },
    {
      level: "intermediate",
      q: "How do you know a boosted model is overfitting?",
      a: "Training loss keeps falling while validation loss bottoms out and rises. Stop at the validation minimum (early stopping), lower the learning rate, shallow the trees, or add subsampling and regularisation.",
    },
    {
      level: "intermediate",
      q: "What do XGBoost and LightGBM add over classic gradient boosting?",
      a: "Second-order (Newton) steps, explicit L1/L2 regularisation on leaf weights, histogram-based split finding, sparse-aware handling of missing values, column subsampling and heavy engineering for speed. LightGBM grows leaf-wise with histogram bins; CatBoost handles categorical features natively.",
    },
    {
      level: "advanced",
      q: "How does gradient boosting do classification?",
      a: "It boosts log-odds. The loss is log-loss, the pseudo-residual is $y - p$, trees are fitted to that, and the final score passes through a sigmoid (or softmax with one tree per class per round).",
    },
  ],
});
