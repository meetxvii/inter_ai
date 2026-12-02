import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Search has no training loss, but it has two functions that play the same role. The **cost function** defines what \"best\" means (the quantity A* minimises along a path), and the **heuristic** is an estimate of the cost still to go. Admissible heuristics keep the answer optimal and only change how much work is done. Inflated heuristics trade optimality for speed. Metrics are path cost, optimality gap and nodes expanded.",
  tryThis:
    "On the **open field** with the mud band on, Dijkstra expands 276 cells and Manhattan 93, and both find the optimal cost 28 by skirting the mud. **Weighted ×3** expands only 50, but its inflated estimate rushes it through the mud: cost 50, a 79% gap. Its row says admissible: **no**.",
  groups: [
    {
      title: "Cost functions and heuristics",
      kind: "objective",
      blurb: "A* expands nodes in order of $f(n) = g(n) + h(n)$: cost so far plus estimated cost to go. $h^*(n)$ is the true cost to go.",
      entries: [
        {
          id: "path-cost",
          name: "Path cost (the objective)",
          formula: "$g(\\text{path}) = \\sum_{(u,v) \\in \\text{path}} c(u, v)$",
          what: "What A* minimises. Uniform costs give the fewest steps; terrain costs (mud, tolls, travel time) change which path is best without changing the algorithm.",
          pros: ["Expresses any additive objective: distance, time, energy, risk"],
          cons: ["Must be non-negative for A*/Dijkstra to be correct", "Non-additive goals (max-risk, multi-objective) need other methods"],
          standard: true,
        },
        {
          id: "zero-heuristic",
          name: "Zero heuristic (Dijkstra / uniform-cost search)",
          formula: "$h(n) = 0$",
          what: "Trivially admissible and consistent: expands outward by cost in every direction.",
          pros: ["Always optimal; no domain knowledge needed", "Computes distances to everything as a by-product"],
          cons: ["Expands the most nodes"],
        },
        {
          id: "manhattan-h",
          name: "Manhattan distance",
          formula: "$|\\Delta r| + |\\Delta c|$ (× minimum step cost)",
          what: "The exact cost on an empty 4-connected grid with unit costs, so it is the tightest simple admissible heuristic there.",
          pros: ["Admissible and consistent on 4-connected grids", "Dramatically fewer expansions than Dijkstra"],
          cons: ["Overestimates on 8-connected grids with diagonal moves", "Loses guidance when obstacles or costly terrain dominate"],
        },
        {
          id: "euclidean-chebyshev",
          name: "Euclidean / Chebyshev distance",
          formula: "$\\sqrt{\\Delta r^2 + \\Delta c^2}$ ,  $\\max(|\\Delta r|, |\\Delta c|)$",
          what: "Smaller than Manhattan on a 4-connected grid: still admissible, but less informed, so they expand more. They are the natural choices for any-angle or 8-connected movement.",
          pros: ["Admissible for more movement models"],
          cons: ["Looser bound = more expansions on 4-connected grids"],
        },
        {
          id: "weighted-astar",
          name: "Weighted A*",
          formula: "$f(n) = g(n) + w\\,h(n),\\ w > 1$",
          what: "Inflates an admissible heuristic. Found paths cost at most $w$ times the optimum, but search becomes greedier and usually much faster.",
          pros: ["Bounded suboptimality with big speed-ups", "Anytime variants (ARA*) shrink $w$ as time allows"],
          cons: ["No longer optimal", "Can waste effort reopening nodes"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "optimality-gap",
          name: "Optimality gap",
          formula: "$\\dfrac{g(\\text{found}) - g^*}{g^*}$",
          what: "How much worse the returned path is than the optimal one. Zero for any admissible heuristic.",
          pros: ["Quantifies what an inadmissible heuristic costs"],
          cons: ["Needs the optimal cost (a Dijkstra run) for comparison"],
          standard: true,
        },
        {
          id: "nodes-expanded",
          name: "Nodes expanded / time",
          formula: "$\\#\\{n : n \\text{ popped from the open list}\\}$",
          what: "The work done. For admissible heuristics, larger (more informed) $h$ never expands more nodes in the consistent case.",
          pros: ["Hardware-independent measure of effort"],
          cons: ["Ignores per-node cost of a heavy heuristic"],
        },
        {
          id: "effective-branching",
          name: "Effective branching factor",
          formula: "$b^*$ such that $N + 1 = 1 + b^* + (b^*)^2 + \\dots + (b^*)^d$",
          what: "The branching factor a uniform tree of depth $d$ would need to contain $N$ expanded nodes. Closer to 1 = better heuristic.",
          pros: ["Comparable across problem sizes"],
          cons: ["Assumes a tree-shaped search"],
        },
        {
          id: "admissible-consistent",
          name: "Admissibility and consistency checks",
          formula: "$h(n) \\le h^*(n)$ ,  $h(n) \\le c(n, n') + h(n')$",
          what: "The properties that guarantee optimality (admissible) and no re-expansions (consistent).",
          pros: ["Predict behaviour without running a benchmark"],
          cons: ["Checking admissibility exactly requires knowing $h^*$"],
        },
      ],
    },
  ],
});
