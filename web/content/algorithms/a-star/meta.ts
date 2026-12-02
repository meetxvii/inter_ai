import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "a-star",
  title: "A* Search",
  family: "generative-rl-search",
  summary: "Shortest-path search that always expands the node with the lowest cost-so-far plus an optimistic guess of the cost to go.",
  tags: ["search", "shortest path", "heuristic", "Dijkstra", "graphs", "planning"],
  prereqs: [],
  related: ["minimax-alpha-beta", "mcts", "mdp-value-iteration"],
  task: "search-graph",
  compute: "live",
  status: "rough",
  scenes: [{ id: "FloodVsFocus", title: "Dijkstra floods; A* leans toward the goal" }],
  cheatsheet: {
    time: { train: "n/a", predict: "$O(E \\log V)$ with a binary heap; far fewer expansions with a good heuristic" },
    space: "$O(V)$: open and closed sets (often the real bottleneck)",
    equations: ["$f(n) = g(n) + h(n)$", "Admissible: $h(n) \\le h^*(n)$ (never overestimates) ⇒ optimal", "Consistent: $h(n) \\le c(n, n') + h(n')$ ⇒ no node re-expanded"],
    hyperparams: [
      { name: "Heuristic h", effect: "Closer to the true cost = fewer expansions. h = 0 gives Dijkstra." },
      { name: "Weight w in g + w·h", effect: "w > 1 expands fewer nodes but may return a path up to w times too long." },
    ],
    assumptions: ["Non-negative edge costs", "A heuristic that is cheap to compute"],
    failureModes: ["An overestimating heuristic loses optimality", "Memory blows up on huge graphs (use IDA* or beam search)"],
    useWhen: ["Path planning on maps, games, robotics", "Any shortest-path problem with a good distance estimate"],
    avoidWhen: ["No useful heuristic (plain Dijkstra/BFS)", "The graph doesn't fit in memory"],
  },
  interview: [
    { level: "basic", q: "How does A* decide which node to expand?", a: "It keeps a priority queue ordered by f = g + h: the exact cost from the start (g) plus the estimated cost to the goal (h), and always expands the lowest f." },
    { level: "basic", q: "How is A* related to Dijkstra and greedy best-first search?", a: "With h = 0, A* is Dijkstra (expands by g only). Ignoring g and using only h gives greedy best-first, which is fast but not optimal. A* balances both." },
    { level: "intermediate", q: "What makes a heuristic admissible, and why does it matter?", a: "It never overestimates the true remaining cost. Then A* can't close the goal through a worse path before a better one, so the first path found to the goal is optimal." },
    { level: "intermediate", q: "Manhattan or Euclidean on a 4-connected grid?", a: "Both are admissible, but Manhattan equals the true cost on an empty 4-connected grid, so it's tighter and expands fewer nodes. Euclidean is the right choice when diagonal or any-angle moves are allowed." },
    { level: "advanced", q: "What do you do when A* runs out of memory?", a: "Use IDA* (iterative-deepening on f, linear memory), SMA* (bounded memory), beam search (keep only the best k, losing optimality), or hierarchical/abstracted maps." },
  ],
});
