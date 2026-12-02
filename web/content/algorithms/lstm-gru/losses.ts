import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "LSTMs and GRUs are workhorses for **forecasting**, where the choice of loss decides what the forecast *is*: the conditional mean (MSE), the median (MAE), something in between (Huber), or a chosen quantile (pinball loss) for intervals and asymmetric costs. Forecast metrics then have their own scale problems, hence MAPE, sMAPE and MASE.",
  tryThis:
    "Add 6 demand spikes: the MSE forecaster chases them and ends up with a worse **MAE** and **MASE** than the MAE and Huber forecasters. Spikes also reach the lag inputs, so every forecaster gets a little worse. The τ = 0.9 forecaster sits above roughly 80–90% of test points: the level you'd stock to.",
  groups: [
    {
      title: "Training losses for sequence forecasting",
      kind: "objective",
      blurb: "Per-step losses summed over the forecast horizon (and over series).",
      entries: [
        {
          id: "mse-forecast",
          name: "MSE",
          formula: "$\\frac1H\\sum_{h=1}^{H} (y_{t+h} - \\hat y_{t+h})^2$",
          what: "Forecasts the conditional mean. The default for many sequence models.",
          pros: ["Smooth gradients through the recurrent net", "Optimal for RMSE"],
          cons: ["Spikes and promotions drag the forecast up", "Penalises large series far more than small ones when training across many series"],
          standard: true,
        },
        {
          id: "mae-forecast",
          name: "MAE",
          formula: "$\\frac1H\\sum_h |y_{t+h} - \\hat y_{t+h}|$",
          what: "Forecasts the conditional median: robust to rare spikes.",
          pros: ["Robust", "Optimal for MAE and MASE"],
          cons: ["Constant-size gradients make the end of training jittery", "Forecasts zero for intermittent demand that is mostly zero"],
        },
        {
          id: "huber-forecast",
          name: "Huber",
          formula: "$\\tfrac12 e^2$ if $|e| \\le \\delta$, else $\\delta(|e| - \\tfrac\\delta2)$",
          what: "MSE near the forecast, MAE far from it.",
          pros: ["Robust and smooth"],
          cons: ["$\\delta$ depends on each series' scale (normalise series first)"],
        },
        {
          id: "pinball-forecast",
          name: "Quantile (pinball) loss",
          formula: "$\\sum_h \\max\\big(\\tau e_h,\\ (\\tau-1)e_h\\big)$",
          what: "Train one output per quantile (e.g. 0.1, 0.5, 0.9) to get prediction intervals. DeepAR- and TFT-style models use it or a likelihood.",
          pros: ["Probabilistic forecasts without assuming a distribution", "Encodes asymmetric costs (stock-outs vs overstock)"],
          cons: ["Quantiles can cross", "One output head per quantile"],
        },
        {
          id: "gaussian-nll",
          name: "Gaussian / negative-binomial log-likelihood",
          formula: "$\\frac{(y - \\mu)^2}{2\\sigma^2} + \\log \\sigma$",
          what: "Predict a distribution's parameters (mean and scale) and maximise likelihood. DeepAR uses negative binomial for counts.",
          pros: ["Full predictive distribution", "Learns per-step uncertainty"],
          cons: ["Wrong distribution assumptions give wrong intervals", "$\\sigma$ can collapse without care"],
        },
      ],
    },
    {
      title: "Forecast metrics",
      kind: "metric",
      entries: [
        {
          id: "rmse-mae-forecast",
          name: "RMSE / MAE",
          formula: "$\\sqrt{\\overline{e^2}}$ ,  $\\overline{|e|}$",
          what: "Error in the series' units. Fine for one series; not comparable across series of different scale.",
          pros: ["Interpretable units"],
          cons: ["Scale-dependent"],
        },
        {
          id: "mape",
          name: "MAPE",
          formula: "$\\frac{100}{n}\\sum \\left|\\frac{y - \\hat y}{y}\\right|$",
          what: "Percentage error. Popular with business users.",
          pros: ["Scale-free, easy to communicate"],
          cons: ["Explodes near zero", "Over-forecasts can cost without limit, under-forecasts at most 100%"],
        },
        {
          id: "smape",
          name: "sMAPE",
          formula: "$\\frac{100}{n}\\sum \\frac{2|y - \\hat y|}{|y| + |\\hat y|}$",
          what: "\"Symmetric\" MAPE, bounded at 200%. Used in the M3/M4 competitions.",
          pros: ["Bounded; handles zeros better than MAPE"],
          cons: ["Not actually symmetric in over- vs under-forecasts", "Unstable when both values are near zero"],
        },
        {
          id: "mase",
          name: "MASE",
          formula: "$\\dfrac{\\text{MAE}}{\\frac{1}{n-m}\\sum_t |y_t - y_{t-m}|}$",
          what: "MAE divided by the in-sample MAE of a seasonal naive forecast. Below 1 = better than \"same as last season\" (Hyndman & Koehler, 2006).",
          pros: ["Scale-free and works with zeros", "Built-in naive baseline"],
          cons: ["Needs a sensible seasonal period $m$"],
          standard: true,
        },
        {
          id: "coverage-forecast",
          name: "Interval coverage and width",
          formula: "$\\frac1n\\sum \\mathbb 1[y \\le \\hat q_\\tau]$ vs $\\tau$",
          what: "Do 90% intervals contain about 90% of outcomes? Report width too: wide intervals cover easily.",
          pros: ["Checks probabilistic calibration"],
          cons: ["Needs many test points per series"],
        },
      ],
    },
  ],
});
