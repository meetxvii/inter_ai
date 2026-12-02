import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Q-learning's update $Q \\leftarrow Q + \\alpha\\,\\delta$ with TD error $\\delta = r + \\gamma\\max_{a'}Q(s',a') - Q(s,a)$ is a gradient step on the **squared TD error** $\\tfrac12\\delta^2$ (treating the target as fixed). DQN made the loss explicit, and swapping it is a real design choice: Huber loss and reward clipping were how DQN survived wildly different reward scales across Atari games.",
  tryThis:
    "With 10% reward noise of ±10, squared TD's Q-values end about three times further from Q* than Huber's, and its greedy policy gives up the most return. Set the noise to 0%: the losses become nearly equivalent. Reward clipping looks robust but changes the rewards themselves, so on other problems it can change which policy is optimal.",
  groups: [
    {
      title: "TD losses",
      kind: "objective",
      blurb: "The target $y = r + \\gamma\\max_{a'} Q_{\\theta^-}(s', a')$ is treated as a constant (a separate target network in DQN).",
      entries: [
        {
          id: "squared-td",
          name: "Squared TD error",
          formula: "$\\tfrac12\\big(y - Q_\\theta(s,a)\\big)^2$",
          what: "Tabular Q-learning's update is exactly an SGD step on this. Estimates the **mean** return.",
          pros: ["Unbiased for the expected return", "Simple; matches the Bellman equation"],
          cons: ["One rare, huge reward produces a huge update", "Gradients scale with the reward scale"],
          standard: true,
        },
        {
          id: "huber-td",
          name: "Huber TD loss (DQN)",
          formula: "$\\tfrac12\\delta^2$ if $|\\delta| \\le \\kappa$, else $\\kappa(|\\delta| - \\tfrac\\kappa2)$",
          what: "Squared near zero, linear for large errors, so each update's size is capped at $\\alpha\\kappa$. DQN's \"error clipping\" is equivalent to this with κ = 1.",
          pros: ["Robust to heavy-tailed rewards and target spikes", "Default in many DQN implementations (`SmoothL1Loss`)"],
          cons: ["Large but genuine errors are corrected slowly", "κ depends on the reward scale"],
        },
        {
          id: "absolute-td",
          name: "Absolute TD error",
          formula: "$|\\delta|$",
          what: "Fixed-size updates in the direction of the error, so the estimate tracks a **median** of the returns rather than the mean.",
          pros: ["Very robust to outliers"],
          cons: ["Median ≠ mean for skewed returns, so values (and policy) are biased", "Constant step size never settles exactly"],
        },
        {
          id: "reward-clipping",
          name: "Reward clipping",
          formula: "$r \\leftarrow \\operatorname{clip}(r, -1, 1)$ before the squared loss",
          what: "DQN clipped Atari rewards to ±1 so one learning rate worked across games. It changes the MDP, not just the loss.",
          pros: ["Uniform scale across tasks; robust"],
          cons: ["Can't tell +1 from +100: may change the optimal policy"],
        },
        {
          id: "distributional",
          name: "Distributional losses (C51, QR-DQN)",
          formula: "$\\mathrm{KL}\\big(\\Phi\\,\\mathcal T Z \\,\\Vert\\, Z_\\theta\\big)$ or quantile Huber loss",
          what: "Learn the whole return distribution instead of its mean, using a cross-entropy on projected categorical returns (C51) or quantile regression (QR-DQN).",
          pros: ["Richer learning signal; state-of-the-art Atari results", "Risk-sensitive control"],
          cons: ["More outputs and hyperparameters"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "episode-return",
          name: "Average episode return (greedy policy)",
          formula: "$\\frac1N\\sum_{i} \\sum_t \\gamma^t r_t^{(i)}$",
          what: "The real objective, measured by running the greedy (ε = 0 or small) policy. Average over seeds: RL results vary a lot between runs.",
          pros: ["Measures what you want"],
          cons: ["High variance; needs many episodes and seeds"],
          standard: true,
        },
        {
          id: "q-error",
          name: "Value error vs Q*",
          formula: "$\\text{RMSE}(Q, Q^*)$",
          what: "Only available when Q* is known (small MDPs). Shows how much the TD loss choice biases or destabilises the estimates.",
          pros: ["Isolates estimation quality"],
          cons: ["Unavailable in real problems"],
        },
        {
          id: "td-error-metric",
          name: "TD error magnitude",
          formula: "$\\mathbb E|\\delta|$",
          what: "A training diagnostic. Large or growing TD errors mean divergence (the deadly triad: function approximation, bootstrapping, off-policy data).",
          pros: ["Cheap; spikes flag instability"],
          cons: ["Small TD error ≠ good policy (it can be consistently wrong)"],
        },
        {
          id: "overestimation",
          name: "Overestimation bias",
          formula: "$\\mathbb E[\\max_a Q(s,a)] - \\mathbb E[\\text{actual return}]$",
          what: "The max over noisy estimates is biased upward. Double Q-learning uses one estimator to pick the action and another to value it.",
          pros: ["Explains why Double DQN helps"],
          cons: ["Needs Monte Carlo returns to measure"],
        },
      ],
    },
  ],
});
