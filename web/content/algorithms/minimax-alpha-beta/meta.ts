import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "minimax-alpha-beta",
  title: "Minimax & Alpha-Beta",
  family: "generative-rl-search",
  summary: "Pick the move that is best assuming the opponent always replies with their best move, and skip branches that can't change the answer.",
  tags: ["game search", "adversarial search", "alpha-beta pruning", "game tree", "chess engines"],
  prereqs: [],
  related: ["mcts", "a-star", "mdp-value-iteration"],
  task: "game-tree",
  compute: "live",
  status: "rough",
  scenes: [{ id: "BackUpValues", title: "Values back up the tree; alpha-beta skips what can't matter" }],
  cheatsheet: {
    time: { train: "n/a", predict: "Minimax $O(b^d)$; alpha-beta $O(b^{d/2})$ with perfect ordering" },
    space: "$O(bd)$ (depth-first)",
    equations: [
      "$V(s) = \\max_a V(s')$ on your turn, $\\min_a V(s')$ on theirs",
      "Alpha-beta: prune when $\\alpha \\ge \\beta$ (α = best guaranteed for max, β = for min)",
      "Negamax: $V(s) = \\max_a -V(s')$",
    ],
    hyperparams: [
      { name: "Search depth", effect: "Deeper = stronger and exponentially slower; use iterative deepening." },
      { name: "Move ordering", effect: "Try likely-best moves first (captures, killer moves, previous best) to prune far more." },
      { name: "Evaluation function", effect: "Scores non-terminal positions at the depth limit; most of an engine's knowledge lives here." },
    ],
    assumptions: ["Two-player, zero-sum, perfect information", "The opponent plays optimally"],
    failureModes: ["Exponential cost: huge branching (Go) defeats it", "Horizon effect: a threat just past the depth limit is invisible", "Bad evaluation functions give confident nonsense"],
    useWhen: ["Chess-like games with a good evaluation function", "Small games solved exactly"],
    avoidWhen: ["Huge branching factor or no good evaluation function (use MCTS)"],
  },
  interview: [
    { level: "basic", q: "How does minimax choose a move?", a: "It searches the game tree, assuming you maximise and the opponent minimises your score at every turn, backs those values up from the leaves, and plays the move with the best backed-up value." },
    { level: "basic", q: "What does alpha-beta pruning skip, and does it change the result?", a: "Branches that can't affect the final decision: once the opponent has a reply that's already worse for you than an alternative you have, the rest of that subtree doesn't matter. The chosen move and value are identical to plain minimax." },
    { level: "intermediate", q: "Why does move ordering matter so much?", a: "Alpha-beta prunes most when the best move is searched first. With perfect ordering it examines about $b^{d/2}$ nodes instead of $b^d$, effectively doubling the reachable depth." },
    { level: "intermediate", q: "What happens in games too large to search to the end?", a: "Search to a fixed depth and score positions with an evaluation function; use iterative deepening, transposition tables and quiescence search to fight the horizon effect." },
    { level: "advanced", q: "Minimax vs Monte Carlo tree search?", a: "Minimax needs an evaluation function and explores uniformly (pruning aside). MCTS needs only the rules, samples promising moves more, and handles huge branching factors, which is why it (plus neural networks) beat humans at Go." },
  ],
});
