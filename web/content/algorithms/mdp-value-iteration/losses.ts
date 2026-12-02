import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Value iteration has no training loss in the ML sense: it applies the Bellman optimality operator until the values stop changing. The quantity it drives to zero is the **Bellman residual**. With function approximation that becomes an actual loss to minimise (mean-squared Bellman error). The metrics that matter are different: how far the values are from $V^*$, and how much return the greedy policy gives up.",
  tryThis:
    "Watch the **policy regret** line: it drops to exactly 0 several sweeps before the residual reaches ε, because the greedy policy is right before its values are. Raise γ to 0.99 and every curve slows down (it contracts at rate γ per sweep). Compare how many sweeps each **stopping rule** spends.",
  groups: [
    {
      title: "Bellman objectives",
      kind: "objective",
      blurb: "$T$ is the Bellman optimality operator: $(TV)(s) = \\max_a \\sum_{s'} P(s'|s,a)[r + \\gamma V(s')]$.",
      entries: [
        {
          id: "bellman-residual",
          name: "Bellman residual (sup norm)",
          formula: "$\\lVert TV_k - V_k \\rVert_\\infty = \\lVert V_{k+1} - V_k\\rVert_\\infty$",
          what: "$T$ is a γ-contraction, so this shrinks by at least a factor γ per sweep and bounds the true error: $\\lVert V_k - V^*\\rVert_\\infty \\le \\frac{\\gamma}{1-\\gamma}\\lVert V_k - V_{k-1}\\rVert_\\infty$.",
          pros: ["Computable without knowing $V^*$", "Gives provable stopping rules"],
          cons: ["Converges slowly when γ is close to 1", "Says nothing directly about the policy"],
          standard: true,
        },
        {
          id: "msbe",
          name: "Mean-squared Bellman error",
          formula: "$\\mathbb E_{s \\sim d}\\big[(TV_\\theta(s) - V_\\theta(s))^2\\big]$",
          what: "With a parametric $V_\\theta$ (linear or a network), minimise the squared residual over a state distribution $d$. Fitted value iteration and DQN regress toward a fixed target $TV_{\\theta^-}$ instead.",
          pros: ["Scales to large or continuous state spaces"],
          cons: ["Residual minimisation is slow and biased with stochastic transitions (double-sampling problem)", "No contraction guarantee with function approximation"],
        },
        {
          id: "projected-bellman",
          name: "Projected Bellman error",
          formula: "$\\lVert \\Pi\\,TV_\\theta - V_\\theta \\rVert_d^2$",
          what: "Bellman error after projecting back onto the function class; the fixed point TD methods converge to (GTD, TDC minimise it directly).",
          pros: ["Stable off-policy learning with linear features"],
          cons: ["Two-timescale algorithms; more hyperparameters"],
        },
        {
          id: "lp-formulation",
          name: "Linear-programming formulation",
          formula: "$\\min_V \\sum_s \\mu(s)V(s)$ s.t. $V(s) \\ge r + \\gamma\\sum_{s'}P(s'|s,a)V(s')\\ \\forall s, a$",
          what: "$V^*$ is the smallest value function satisfying every Bellman inequality. Solvable exactly with an LP solver.",
          pros: ["Exact in polynomial time", "Basis of approximate-LP methods and constraints"],
          cons: ["One constraint per state-action pair: impractical for large MDPs"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "policy-regret",
          name: "Policy regret (suboptimality)",
          formula: "$\\lVert V^* - V^{\\pi_k}\\rVert_\\infty$ ,  $V^*(s_0) - V^{\\pi_k}(s_0)$",
          what: "How much return the greedy policy loses compared with the optimal one, in every state or from the start state. This is the real goal.",
          pros: ["Measures what you'll actually get"],
          cons: ["Needs $V^*$ or extra rollouts to estimate"],
          standard: true,
        },
        {
          id: "value-error",
          name: "Value error",
          formula: "$\\lVert V_k - V^*\\rVert_\\infty$",
          what: "Accuracy of the value estimates themselves. Bounded by $\\frac{\\gamma}{1-\\gamma}$ times the residual.",
          pros: ["Needed when values themselves are used (planning, risk)"],
          cons: ["Can be large while the policy is already optimal"],
        },
        {
          id: "stopping-bound",
          name: "ε-optimality stopping rule",
          formula: "stop when $\\lVert V_{k+1} - V_k\\rVert_\\infty < \\varepsilon\\frac{1-\\gamma}{2\\gamma}$",
          what: "Guarantees the greedy policy is within ε of optimal in every state. Conservative: often many more sweeps than needed.",
          pros: ["A provable guarantee from a measurable quantity"],
          cons: ["Very strict when γ is close to 1"],
        },
        {
          id: "sweeps",
          name: "Sweeps / compute to convergence",
          formula: "$k \\approx \\log(\\varepsilon) / \\log(\\gamma)$",
          what: "Cost grows like $1/(1-\\gamma)$: γ = 0.99 needs about ten times the sweeps of γ = 0.9.",
          pros: ["Predicts run time"],
          cons: ["Policy iteration often needs far fewer (but more expensive) iterations"],
        },
      ],
    },
  ],
});
