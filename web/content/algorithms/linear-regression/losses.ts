import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Ordinary least squares is one loss choice, squared error, applied to a linear model. Keep the line and change the loss and you get a different estimator: the conditional mean, median or a chosen quantile. The metric you report is a separate decision from the loss you train with.",
  tryThis:
    "Raise **Outlier size** to 3: the MSE line tilts toward the outliers while MAE and Huber barely move, and they win **Test RMSE** on the clean data. Then set τ = 0.9 and check that only about 10% of test points sit above the quantile line.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      blurb: "What the fit minimises. All of them are convex for a linear model, so each has one best line.",
      entries: [
        {
          id: "mse",
          name: "Mean squared error (OLS)",
          formula: "$\\frac1n\\sum_i (y_i - \\hat y_i)^2$",
          what: "Squares each residual, so large misses dominate. The minimiser is the conditional **mean**, and for a linear model it has a closed form: $w = (X^\\top X)^{-1}X^\\top y$.",
          pros: ["Closed-form solution, smooth and convex", "Maximum likelihood under Gaussian noise", "Most efficient unbiased linear estimator when its assumptions hold (Gauss–Markov)"],
          cons: ["One outlier can drag the whole line", "Error is in squared units", "Over-weights the noisiest region when noise is heteroscedastic"],
          useWhen: "noise is roughly Gaussian and you want mean predictions.",
          standard: true,
        },
        {
          id: "mae",
          name: "Mean absolute error (LAD)",
          formula: "$\\frac1n\\sum_i |y_i - \\hat y_i|$",
          what: "Every unit of error costs the same, so the fit predicts the conditional **median**. Known as least absolute deviations.",
          pros: ["Robust to outliers in $y$", "Error stays in the units of $y$", "Median prediction suits skewed targets"],
          cons: ["No closed form; solved as a linear program or with subgradients", "Kink at zero; gradient magnitude never shrinks, so plain gradient descent jitters", "Optimum can be non-unique"],
          useWhen: "targets have heavy tails or a few corrupted labels.",
        },
        {
          id: "huber",
          name: "Huber",
          formula: "$\\tfrac12 e^2$ if $|e|\\le\\delta$, else $\\delta(|e| - \\tfrac\\delta2)$",
          what: "Quadratic for small residuals and linear beyond $\\delta$, so it is smooth near the fit and robust far away. `HuberRegressor` in scikit-learn.",
          pros: ["Robust like MAE, smooth like MSE", "Differentiable everywhere, so gradient methods converge cleanly", "$\\delta$ sets how far a point can be before it counts as an outlier"],
          cons: ["$\\delta$ is in units of $y$ and must be tuned (or set from a robust scale estimate)", "No closed form"],
          useWhen: "mostly Gaussian noise plus some outliers.",
        },
        {
          id: "logcosh",
          name: "Log-cosh",
          formula: "$\\frac1n\\sum_i \\log\\cosh(y_i - \\hat y_i)$",
          what: "About $e^2/2$ for small residuals and $|e| - \\log 2$ for large ones: a smooth Huber with the switch fixed near $|e| \\approx 1$.",
          pros: ["Twice differentiable, so it works with Newton-style solvers (e.g. XGBoost custom objectives)", "No threshold to tune"],
          cons: ["Transition point is fixed in units of $y$, so rescaling the target changes its behaviour", "Rare in standard libraries"],
        },
        {
          id: "quantile",
          name: "Quantile (pinball)",
          formula: "$\\frac1n\\sum_i \\max\\big(\\tau e_i,\\,(\\tau - 1)e_i\\big),\\ e_i = y_i - \\hat y_i$",
          what: "Tilts the absolute loss so under-predictions cost $\\tau$ and over-predictions $1-\\tau$. The minimiser is the conditional $\\tau$-quantile; $\\tau = 0.5$ gives MAE.",
          pros: ["Prediction intervals without assuming a noise distribution", "Robust to outliers like MAE", "Asymmetric costs (e.g. stock-outs worse than over-stock)"],
          cons: ["One model per quantile, and separately fitted quantiles can cross", "Kink at zero, like MAE"],
          useWhen: "you need intervals or the cost of error is asymmetric.",
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      blurb: "What you report on held-out data. Pick the metric for the decision being made, then pick a loss that matches it.",
      entries: [
        {
          id: "rmse",
          name: "RMSE",
          formula: "$\\sqrt{\\frac1n\\sum_i (y_i - \\hat y_i)^2}$",
          what: "Square root of MSE, back in the units of $y$. Large errors count more than in MAE.",
          pros: ["Same units as the target", "Penalises big misses, which often matter most", "Matches the MSE training objective"],
          cons: ["Dominated by a few large errors and outliers", "Scale-dependent: not comparable across targets"],
          standard: true,
        },
        {
          id: "mae-metric",
          name: "MAE",
          formula: "$\\frac1n\\sum_i |y_i - \\hat y_i|$",
          what: "The average size of a miss. Always $\\le$ RMSE; a large gap between them means a few very large errors.",
          pros: ["Easy to explain: the typical error", "Robust to a handful of outliers"],
          cons: ["Treats one 10-unit miss like ten 1-unit misses", "Scale-dependent"],
        },
        {
          id: "r2",
          name: "R² (coefficient of determination)",
          formula: "$1 - \\dfrac{\\sum_i (y_i - \\hat y_i)^2}{\\sum_i (y_i - \\bar y)^2}$",
          what: "Fraction of the target's variance explained, relative to always predicting the mean. 1 is perfect, 0 is the mean, and it can go negative on test data.",
          pros: ["Unitless, so comparable across targets", "Built-in baseline: the mean predictor"],
          cons: ["Never decreases when you add features on training data (use adjusted R² or a test set)", "Depends on how spread out $y$ is in the sample, not just on model quality"],
        },
        {
          id: "mape",
          name: "MAPE",
          formula: "$\\frac{100\\%}{n}\\sum_i \\left|\\frac{y_i - \\hat y_i}{y_i}\\right|$",
          what: "Average error as a percentage of the true value. Popular in business forecasting.",
          pros: ["Scale-free and easy for stakeholders to read", "Comparable across series of different size"],
          cons: ["Undefined at $y = 0$ and explodes near it", "Asymmetric: an under-forecast costs at most 100%, an over-forecast has no cap", "Optimising it biases predictions low"],
        },
      ],
    },
  ],
});
