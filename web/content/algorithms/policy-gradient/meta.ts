import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "policy-gradient",
  title: "Policy Gradient (REINFORCE)",
  family: "generative-rl-search",
  summary: "Learn a policy directly: after each episode, make the actions that preceded high returns more likely and the rest less likely.",
  tags: ["reinforcement learning", "REINFORCE", "baseline", "actor-critic", "PPO", "on-policy"],
  prereqs: ["q-learning"],
  related: ["q-learning", "mdp-value-iteration", "mcts"],
  task: "rl-gridworld",
  compute: "live",
  status: "rough",
  scenes: [{ id: "ReinforceGood", title: "Good episodes make their actions likelier" }],
  cheatsheet: {
    time: { train: "$O(T)$ per episode of length T", predict: "$O(|A|)$" },
    space: "Policy parameters only",
    equations: [
      "$\\nabla_\\theta J = \\mathbb E\\big[\\sum_t \\nabla_\\theta \\log \\pi_\\theta(a_t\\mid s_t)\\,(G_t - b(s_t))\\big]$",
      "$G_t = \\sum_{k\\ge t} \\gamma^{k-t} r_{k+1}$",
      "Softmax: $\\nabla_{\\theta_{s,a'}} \\log \\pi(a\\mid s) = [a' = a] - \\pi(a'\\mid s)$",
      "PPO clips the ratio $\\pi_\\theta / \\pi_{\\text{old}}$ to $[1-\\epsilon, 1+\\epsilon]$",
    ],
    hyperparams: [
      { name: "Learning rate", effect: "Policy updates are noisy; too large collapses the policy prematurely." },
      { name: "Baseline", effect: "Subtracting an estimate of the expected return cuts variance without adding bias." },
      { name: "Entropy bonus", effect: "Keeps the policy exploring." },
    ],
    assumptions: ["Episodes can be sampled from the current policy (on-policy)"],
    failureModes: ["High variance: slow, noisy learning without a baseline", "Sample-inefficient: every update needs fresh episodes", "Can converge to a local optimum"],
    useWhen: ["Continuous or large action spaces", "Stochastic policies are needed", "Fine-tuning language models with rewards (RLHF uses PPO)"],
    avoidWhen: ["Small discrete problems where Q-learning is far more sample-efficient"],
  },
  interview: [
    { level: "basic", q: "What does REINFORCE do, in words?", a: "Run an episode with the current stochastic policy, then increase the log-probability of each action taken in proportion to the return that followed it. Good outcomes reinforce the choices that led to them." },
    { level: "intermediate", q: "Why subtract a baseline?", a: "Returns are noisy, so the gradient estimate has high variance. Subtracting a baseline (e.g. average return or a learned value V(s)) doesn't change the expected gradient, because $\\mathbb E[\\nabla \\log \\pi \\cdot b] = 0$, but makes it far less noisy." },
    { level: "intermediate", q: "Policy gradients vs Q-learning?", a: "Policy gradients optimise the policy directly, handle continuous actions and stochastic policies, and are on-policy (need fresh data). Value methods like Q-learning are off-policy and sample-efficient but need a max over actions." },
    { level: "advanced", q: "What do actor-critic methods and PPO add?", a: "Actor-critic learns a value function (critic) to use as the baseline and bootstrap the return, cutting variance further. PPO limits each update by clipping the probability ratio between new and old policy, which keeps training stable." },
    { level: "advanced", q: "Where are policy gradients used in LLMs?", a: "RLHF fine-tunes a language model (the policy) with PPO or variants to maximise a learned reward model's score, with a KL penalty that keeps it close to the original model." },
  ],
});
