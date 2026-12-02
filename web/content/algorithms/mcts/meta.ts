import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "mcts",
  title: "Monte Carlo Tree Search",
  family: "generative-rl-search",
  summary: "Grow a search tree by repeatedly playing out random games, spending more simulations on moves that look promising.",
  tags: ["game search", "UCT", "UCB1", "random playouts", "AlphaZero", "planning"],
  prereqs: ["minimax-alpha-beta"],
  related: ["minimax-alpha-beta", "policy-gradient", "q-learning"],
  task: "game-tree",
  compute: "live",
  status: "rough",
  scenes: [{ id: "FourPhases", title: "Select, expand, simulate, backpropagate" }],
  cheatsheet: {
    time: { train: "n/a", predict: "$O(\\text{iterations} \\times \\text{playout length})$, anytime" },
    space: "$O(\\text{iterations})$ tree nodes",
    equations: [
      "UCT: $\\arg\\max_a \; \\frac{W_a}{N_a} + c\\sqrt{\\frac{\\ln N}{N_a}}$",
      "AlphaZero PUCT: $Q(s,a) + c\\,P(s,a)\\frac{\\sqrt{N}}{1 + N_a}$",
      "Final move: the most-visited child (robust)",
    ],
    hyperparams: [
      { name: "Iterations / time budget", effect: "More = stronger; MCTS can stop at any time with a usable answer." },
      { name: "Exploration c", effect: "Higher explores rarely-tried moves; lower focuses on current favourites. √2 is the classic default." },
      { name: "Playout policy", effect: "Random is unbiased but noisy; smarter or learned rollouts (or a value network) are much stronger." },
    ],
    assumptions: ["A simulator of the game or environment", "Playouts carry signal about move quality"],
    failureModes: ["Traps: a narrow forced line that random playouts rarely find", "Slow in games with long random playouts", "Weak with too few iterations"],
    useWhen: ["Huge branching factors (Go)", "No good evaluation function", "Anytime planning with a simulator"],
    avoidWhen: ["Small games solvable exactly", "Tactical games where minimax with a strong evaluation function is cheaper"],
  },
  interview: [
    { level: "basic", q: "What are the four phases of one MCTS iteration?", a: "Selection (walk down the tree with a bandit rule such as UCT), expansion (add one new child), simulation (play out the game, often randomly), backpropagation (update visit counts and wins along the path)." },
    { level: "intermediate", q: "What does UCT balance?", a: "Exploitation (average reward of a move) against exploration (a bonus that grows for moves tried rarely relative to their parent). It's the UCB1 bandit formula applied at every tree node." },
    { level: "intermediate", q: "Why pick the most-visited move rather than the best average?", a: "Visit counts are robust: a move with a high average from few visits may be lucky. UCT already sends most visits to the best move, so the most-visited child is a stable choice." },
    { level: "advanced", q: "How did AlphaGo/AlphaZero change MCTS?", a: "They replaced random rollouts with a value network that scores positions and guided selection with a policy network's move priors (PUCT). Self-play then trained both networks on MCTS's own improved move choices." },
    { level: "advanced", q: "When does MCTS struggle compared with minimax?", a: "In sharp tactical positions with narrow winning lines (traps): random playouts rarely find the one refutation, so the averages mislead it. Minimax with a good evaluation function sees such tactics exactly within its depth." },
  ],
});
