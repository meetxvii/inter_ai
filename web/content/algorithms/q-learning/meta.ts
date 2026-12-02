import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "q-learning",
  title: "Q-Learning",
  family: "generative-rl-search",
  summary: "Learn how good each action is in each state from trial and error alone, by nudging estimates toward reward plus the best next estimate.",
  tags: ["reinforcement learning", "temporal difference", "off-policy", "exploration", "epsilon-greedy", "DQN"],
  prereqs: ["mdp-value-iteration"],
  related: ["policy-gradient", "mdp-value-iteration", "mcts"],
  task: "rl-gridworld",
  compute: "live",
  status: "rough",
  scenes: [{ id: "TrialAndError", title: "From random wandering to arrows that point at the goal" }],
  cheatsheet: {
    time: { train: "$O(|A|)$ per step", predict: "$O(|A|)$" },
    space: "$O(|S||A|)$ table (or a network for DQN)",
    equations: [
      "$Q(s,a) \\leftarrow Q(s,a) + \\alpha\\,[r + \\gamma \\max_{a'} Q(s',a') - Q(s,a)]$",
      "SARSA (on-policy): target $r + \\gamma Q(s', a')$ with the action actually taken",
      "ε-greedy: random action with probability ε, else $\\arg\\max_a Q(s,a)$",
    ],
    hyperparams: [
      { name: "α (learning rate)", effect: "How far each update moves the estimate. Too high is noisy, too low is slow." },
      { name: "ε (exploration)", effect: "Explore enough to find rewards; decay it over time." },
      { name: "γ (discount)", effect: "Horizon of what the agent cares about." },
    ],
    assumptions: ["Markov states", "Every state-action pair keeps being visited (for convergence)"],
    failureModes: ["Too little exploration: stuck on a mediocre policy", "Huge state spaces need function approximation (and become unstable)", "Max over noisy estimates overestimates values (use Double Q-learning)"],
    useWhen: ["Small discrete problems with an unknown model", "As the base of DQN for larger ones"],
    avoidWhen: ["Continuous actions (use policy gradients or actor-critic)"],
  },
  interview: [
    { level: "basic", q: "What is Q(s, a)?", a: "The expected discounted return of taking action a in state s and acting optimally afterwards. Once you know Q, the best policy is just argmax over actions." },
    { level: "basic", q: "Why is Q-learning called off-policy?", a: "Its target uses the best next action (max), not the one the exploring agent actually takes, so it learns the greedy policy's values while following an ε-greedy one." },
    { level: "intermediate", q: "Q-learning vs SARSA on the cliff walk?", a: "Q-learning learns the optimal path right along the cliff edge (its target ignores exploration), but occasionally falls while exploring. SARSA accounts for its own random moves and learns a safer path further from the edge." },
    { level: "intermediate", q: "How do you balance exploration and exploitation?", a: "ε-greedy with ε decaying over time, optimistic initial values, softmax/Boltzmann exploration, or uncertainty bonuses (UCB, count-based)." },
    { level: "advanced", q: "What made DQN work with neural networks?", a: "Experience replay (break correlations between consecutive samples), a separate slowly-updated target network (stop the target moving with every update), plus reward clipping and frame stacking. Later: Double DQN, dueling heads, prioritised replay." },
  ],
});
