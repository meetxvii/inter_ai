import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "mdp-value-iteration",
  title: "MDPs & Value Iteration",
  family: "generative-rl-search",
  summary: "When you know the rules of the world, compute how good every state is by repeatedly applying the Bellman equation, then act greedily.",
  tags: ["reinforcement learning", "MDP", "Bellman equation", "dynamic programming", "planning", "discount"],
  prereqs: [],
  related: ["q-learning", "policy-gradient", "a-star"],
  task: "rl-gridworld",
  compute: "live",
  status: "rough",
  scenes: [{ id: "ValueFlow", title: "Value flows backwards from the goal, one sweep at a time" }],
  cheatsheet: {
    time: { train: "$O(|S|^2|A|)$ per sweep (sparse transitions: $O(|S||A|)$)", predict: "$O(|A|)$ per state" },
    space: "$O(|S|)$ values",
    equations: [
      "$V(s) \\leftarrow \\max_a \\sum_{s'} P(s'\\mid s,a)\\,[R(s') + \\gamma V(s')]$",
      "$\\pi(s) = \\arg\\max_a \\sum_{s'} P(s'\\mid s,a)\\,[R(s') + \\gamma V(s')]$",
      "Contraction: $\\|V_{k+1} - V^*\\|_\\infty \\le \\gamma \\|V_k - V^*\\|_\\infty$",
    ],
    hyperparams: [
      { name: "Discount γ", effect: "How much future reward counts. Low γ = short-sighted; γ → 1 = patient (and slower to converge)." },
      { name: "Living reward", effect: "Negative per-step cost pushes toward short paths; too negative and diving into the pit looks attractive." },
      { name: "Tolerance", effect: "Stop when the largest change per sweep is tiny." },
    ],
    assumptions: ["The transition model and rewards are known", "The state space is small enough to enumerate"],
    failureModes: ["Doesn't scale to huge or continuous state spaces", "A wrong model gives a confidently wrong policy"],
    useWhen: ["Planning with a known model (inventory, routing, games with known rules)"],
    avoidWhen: ["The model is unknown (use Q-learning or policy gradients)", "Enormous state spaces (use function approximation)"],
  },
  interview: [
    { level: "basic", q: "What is a Markov decision process?", a: "States, actions, transition probabilities P(s'|s,a), rewards and a discount γ, with the Markov property: the next state depends only on the current state and action." },
    { level: "basic", q: "What does the Bellman optimality equation say?", a: "The value of a state is the best action's expected immediate reward plus the discounted value of where you land: $V^*(s) = \\max_a \\sum_{s'} P(s'|s,a)[R + \\gamma V^*(s')]$." },
    { level: "intermediate", q: "Why does value iteration converge?", a: "The Bellman update is a γ-contraction in the max norm: every sweep shrinks the distance to the true values by at least a factor γ, so the error decays geometrically to the unique fixed point." },
    { level: "intermediate", q: "Value iteration vs policy iteration?", a: "Value iteration does one cheap max-backup per sweep. Policy iteration alternates full policy evaluation and greedy improvement: fewer iterations, each more expensive. Both reach the optimal policy." },
    { level: "advanced", q: "How does the living reward change behaviour in a gridworld?", a: "A small negative step cost makes the agent hurry; a large one can make jumping into the pit (−1) better than wandering; a positive one makes it avoid terminating at all." },
  ],
});
