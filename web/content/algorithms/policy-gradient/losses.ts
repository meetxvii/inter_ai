import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Policy-gradient methods maximise expected return $J(\\theta) = \\mathbb E_{\\pi_\\theta}[R]$, but they never differentiate $J$ directly: they optimise a **surrogate** whose gradient matches $\\nabla J$ in expectation. The surrogates differ in variance (baselines, advantages), step-size safety (PPO's clipping, TRPO's KL constraint) and exploration (entropy bonuses).",
  tryThis:
    "Raise the **reward offset** from 0 to 5: the best arm doesn't change, but plain REINFORCE's **gradient variance** jumps about 12-fold (to about 35× the baseline versions'). Compare **final entropy**: the entropy bonus keeps the policy more exploratory, while PPO, reusing each batch for 4 clipped epochs, commits fastest and has the lowest regret.",
  groups: [
    {
      title: "Surrogate objectives",
      kind: "objective",
      blurb: "Maximised (gradient ascent). $A$ = advantage, $r(\\theta) = \\pi_\\theta(a|s)/\\pi_{\\text{old}}(a|s)$.",
      entries: [
        {
          id: "reinforce",
          name: "REINFORCE (score-function estimator)",
          formula: "$\\nabla J = \\mathbb E\\big[\\textstyle\\sum_t \\nabla\\log\\pi_\\theta(a_t|s_t)\\, G_t\\big]$",
          what: "Push up the log-probability of actions in proportion to the return that followed. Unbiased, but the return's raw scale multiplies every gradient.",
          pros: ["Unbiased; needs no value function", "Works with any differentiable policy"],
          cons: ["Very high variance, especially when all rewards share a large offset", "One gradient step per batch of samples"],
        },
        {
          id: "baseline",
          name: "REINFORCE with a baseline / advantage",
          formula: "$\\mathbb E\\big[\\nabla\\log\\pi_\\theta(a|s)\\,(G - b(s))\\big]$",
          what: "Subtracting any action-independent baseline leaves the gradient unbiased and can cut variance massively. With $b = V(s)$ the weight is the advantage; actor-critic learns $V$ alongside.",
          pros: ["Same expectation, far lower variance", "Basis of A2C/A3C (with GAE for advantages)"],
          cons: ["Needs a value estimate; a poor critic can add bias via bootstrapping"],
          standard: true,
        },
        {
          id: "entropy-bonus",
          name: "Entropy bonus",
          formula: "$J + \\beta\\,\\mathbb E\\big[H(\\pi_\\theta(\\cdot|s))\\big]$",
          what: "Rewards keeping the policy stochastic, delaying premature commitment to one action.",
          pros: ["Better exploration; avoids collapsing onto a mediocre action"],
          cons: ["β must be tuned (or decayed); too much slows learning"],
        },
        {
          id: "ppo-clip",
          name: "PPO clipped surrogate",
          formula: "$\\mathbb E\\big[\\min\\big(r(\\theta)A,\\ \\operatorname{clip}(r(\\theta), 1-\\epsilon, 1+\\epsilon)A\\big)\\big]$",
          what: "Lets you take several gradient epochs on the same batch, while removing the incentive to move the policy's probabilities more than about ±ε from the old policy.",
          pros: ["Sample-efficient (reuses batches) and stable", "The default in modern RL and RLHF"],
          cons: ["Clipping is a heuristic trust region, not a guarantee", "Many implementation details matter"],
        },
        {
          id: "trpo",
          name: "TRPO / KL-constrained surrogate",
          formula: "$\\max_\\theta \\mathbb E[r(\\theta)A]$ s.t. $\\mathbb E\\,\\mathrm{KL}(\\pi_{\\text{old}}\\Vert\\pi_\\theta) \\le \\delta$",
          what: "An explicit trust region, solved with conjugate gradients and a line search. Monotonic-improvement guarantees (approximately).",
          pros: ["Principled step-size control"],
          cons: ["Second-order machinery; more complex than PPO"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "average-return",
          name: "Average return / learning curve",
          formula: "$\\bar G$ vs environment steps",
          what: "The objective itself, plotted against samples used. Report mean and spread over several seeds.",
          pros: ["What you actually care about"],
          cons: ["Noisy; single-seed curves are misleading"],
          standard: true,
        },
        {
          id: "regret",
          name: "Cumulative regret",
          formula: "$\\sum_t \\big(\\mu^* - \\mathbb E_{\\pi_t}[r]\\big)$",
          what: "Total reward lost while learning, compared with always taking the best action. Standard for bandits.",
          pros: ["Captures both speed and final quality"],
          cons: ["Needs the optimal value $\\mu^*$"],
        },
        {
          id: "grad-variance",
          name: "Gradient variance / SNR",
          formula: "$\\operatorname{Var}[\\hat g]$ ,  $\\lVert \\mathbb E\\hat g\\rVert^2 / \\operatorname{tr}\\operatorname{Var}[\\hat g]$",
          what: "How noisy each gradient estimate is. Baselines, larger batches and GAE all target it.",
          pros: ["Explains slow or erratic learning"],
          cons: ["Needs many estimates at a fixed policy"],
        },
        {
          id: "kl-entropy-monitor",
          name: "Policy entropy and KL per update",
          formula: "$H(\\pi_\\theta)$ ,  $\\mathrm{KL}(\\pi_{\\text{old}}\\Vert\\pi_\\theta)$",
          what: "Entropy collapsing too early means premature convergence; per-update KL much larger than the target means steps are too big (PPO implementations often stop epochs early on KL).",
          pros: ["Early warnings of instability"],
          cons: ["Diagnostic only"],
        },
      ],
    },
  ],
});
