import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "MCTS estimates each move's value by averaging random playouts, so it has two objective-like choices. The **selection rule** (tree policy) decides which move to sample next: UCB1 balances a move's mean result against an exploration bonus, which is a bandit regret objective. The **final-move rule** decides what to play when time runs out. AlphaZero-style MCTS adds learned priors (PUCT), trained with a policy cross-entropy and a value MSE.",
  tryThis:
    "Pick **Uniform (flat Monte Carlo)** with *Most visits*: it chooses an optimal move only about 47% of the time, because uniform sampling gives every move about the same visits, so visits say nothing about quality. Switch **Final move** to *Best mean* and the same search scores about 94%. With UCB1, visits concentrate on good moves and both rules agree.",
  groups: [
    {
      title: "Selection objectives (tree policy)",
      kind: "objective",
      blurb: "$\\bar X_i$ = child's mean result, $n_i$ = its visits, $N$ = parent visits.",
      entries: [
        {
          id: "ucb1",
          name: "UCB1 / UCT",
          formula: "$\\bar X_i + c\\sqrt{\\dfrac{\\ln N}{n_i}}$",
          what: "Optimism in the face of uncertainty: sample the move with the highest upper confidence bound. Minimises regret logarithmically for bandits; UCT applies it recursively and converges to minimax.",
          pros: ["Provable convergence to the optimal move", "One parameter $c$ (√2 in theory for rewards in [0, 1])"],
          cons: ["$c$ needs tuning per game", "Slow in huge branching factors without priors"],
          standard: true,
        },
        {
          id: "puct",
          name: "PUCT (AlphaZero)",
          formula: "$Q(s,a) + c_{\\text{puct}}\\,P(s,a)\\dfrac{\\sqrt{N}}{1 + n_a}$",
          what: "Exploration weighted by a policy network's prior $P$. The network is trained with $(z - v)^2 - \\pi^\\top\\log p + c\\lVert\\theta\\rVert^2$: value MSE, policy cross-entropy to the search's visit distribution, and L2.",
          pros: ["Focuses search on plausible moves; superhuman Go, chess, shogi"],
          cons: ["Needs a trained network", "Expensive"],
        },
        {
          id: "egreedy-mcts",
          name: "ε-greedy selection",
          formula: "best mean with probability $1 - \\varepsilon$, random otherwise",
          what: "A simpler exploration scheme: explores uniformly, not where uncertainty is highest.",
          pros: ["Simple"],
          cons: ["Wastes samples on clearly bad moves; no convergence guarantee with fixed ε"],
        },
        {
          id: "flat-mc",
          name: "Uniform sampling (flat Monte Carlo)",
          formula: "pick a random child",
          what: "No tree policy at all: every move gets about the same number of playouts. Means still converge, but no effort shifts to the promising lines.",
          pros: ["Unbiased per-move estimates"],
          cons: ["No deeper look at the best lines; visit counts carry no information"],
        },
      ],
    },
    {
      title: "Evaluation metrics and final-move rules",
      kind: "metric",
      entries: [
        {
          id: "robust-child",
          name: "Robust child (most visits)",
          formula: "$\\arg\\max_i n_i$",
          what: "The standard final-move rule: under UCB-style selection, visits concentrate on the best move and are more stable than noisy means.",
          pros: ["Robust to a lucky streak on a rarely visited move"],
          cons: ["Meaningless when selection doesn't track quality (uniform sampling)"],
          standard: true,
        },
        {
          id: "max-child",
          name: "Max child (best mean)",
          formula: "$\\arg\\max_i \\bar X_i$",
          what: "Play the move with the best average result. Can pick a move with very few, lucky visits.",
          pros: ["Works with any selection rule"],
          cons: ["High variance for rarely visited moves"],
        },
        {
          id: "optimal-move-rate",
          name: "Optimal-move rate vs iterations",
          formula: "$\\frac1N\\#\\{s : V^*(\\text{chosen}) = V^*(s)\\}$ at budget $B$",
          what: "Decision quality as a function of compute, measured against exact minimax (possible for small games).",
          pros: ["Shows the anytime behaviour of MCTS"],
          cons: ["Needs solved positions"],
        },
        {
          id: "simple-regret",
          name: "Simple regret / win rate",
          formula: "$\\mu^* - \\mu_{\\text{chosen}}$ ;  win rate vs a reference opponent",
          what: "Simple regret measures the quality of the final recommendation (unlike UCB1's cumulative regret). In games, report win rate or Elo against fixed opponents.",
          pros: ["Matches what the final move rule should optimise"],
          cons: ["Needs true values or many games"],
        },
      ],
    },
  ],
});
