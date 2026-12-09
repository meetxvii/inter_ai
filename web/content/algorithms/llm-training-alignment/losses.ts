import { defineLosses } from "@/lib/content/types";

// Each alignment method is an objective on the same SFT model. The metrics expose the trade-off every method makes:
// more reward versus more distance from the model that was trained on real text.
export default defineLosses({
  intro:
    "After pretraining and SFT, **alignment objectives** push the model toward replies people prefer. Every one of them trades reward against distance from the reference model, and the knob that sets the trade ($\\beta$) is the most important number in the recipe.",
  tryThis:
    "Click SFT, then DPO β = 2, then β = 0.5, then β = 0.1. Expected reward rises 1.39 → 1.70 → 1.94 → 2.00, but KL to the SFT model rises 0 → 0.066 → 0.32 → 0.49 and entropy collapses from 1.09 to 0.22 to 0.0002. At β = 0.1 the policy puts all its mass on one reply, exactly what maximising reward with no KL term does. Bad-reply mass falls from 8% to 2% to under 0.1%, so some β between 2 and 0.5 is the sensible region here.",
  groups: [
    {
      title: "Training objectives",
      kind: "objective",
      entries: [
        { id: "sft", name: "Supervised fine-tuning (SFT)", formula: "$\\mathcal{L} = -\\sum_t \\log \\pi_\\theta(y_t \\mid x, y_{<t})$", what: "Next-token cross-entropy on curated (prompt, ideal reply) pairs. The model imitates demonstrations. Replies that never appear in them lose probability.", pros: ["Simple and stable", "Teaches format and tone fast"], cons: ["Only as good as the demonstrations", "Cannot express 'better than'; no signal from comparisons"] },
        { id: "rlhf", name: "RLHF with a KL penalty", formula: "$\\max_\\pi \; \\mathbb{E}[r(x,y)] - \\beta\\, \\text{KL}(\\pi \\,\\|\\, \\pi_{\\text{ref}})$", what: "Train a reward model on human preferences, then optimise the policy (usually with PPO) to maximise reward while a KL term keeps it near the reference. The optimum is $\\pi^* \\propto \\pi_{\\text{ref}}\\, e^{r/\\beta}$.", pros: ["Uses comparisons, which are easier to give than demonstrations", "Can exceed the demonstrators"], cons: ["Complex pipeline with four models", "Unstable; exploits reward-model errors (reward hacking)"] },
        { id: "dpo", name: "Direct preference optimisation (DPO)", formula: "$-\\log \\sigma\\!\\big(\\beta[\\log\\tfrac{\\pi(y_w)}{\\pi_{\\text{ref}}(y_w)} - \\log\\tfrac{\\pi(y_l)}{\\pi_{\\text{ref}}(y_l)}]\\big)$", what: "Optimises the same objective as RLHF in closed form, directly from (chosen, rejected) pairs, with no reward model or RL loop. Its optimum is the same $\\pi^* \\propto \\pi_{\\text{ref}}\\, e^{r/\\beta}$.", pros: ["Simple supervised-style training", "Stable and cheap"], cons: ["Offline: limited to the preference data you have", "Can over-fit pairs and lower the likelihood of both replies"], standard: true },
        { id: "reward-max", name: "Reward maximisation without KL", formula: "$\\max_\\pi \; \\mathbb{E}[r(x,y)]$", what: "Chase the reward with nothing holding the policy back. It converges to the single highest-reward reply and exploits any flaw in the reward.", pros: ["Highest reward on paper"], cons: ["Collapses diversity", "Reward hacking: high score, poor real quality"] },
      ],
    },
    {
      title: "Alignment metrics",
      kind: "metric",
      entries: [
        { id: "expected-reward", name: "Expected reward", formula: "$\\mathbb{E}_{y\\sim\\pi}[r(y)]$", what: "Average reward of a sampled reply. Here the reward is known exactly; in practice it comes from a learned reward model, which is itself imperfect.", pros: ["The thing the objective optimises"], cons: ["A proxy: higher is not always better in reality"], standard: true },
        { id: "kl-ref", name: "KL to the reference", formula: "$\\text{KL}(\\pi \\,\\|\\, \\pi_{\\text{ref}}) = \\sum_y \\pi(y) \\log\\tfrac{\\pi(y)}{\\pi_{\\text{ref}}(y)}$", what: "How far the tuned model moved from the SFT model, in nats. A budget for how much the model is allowed to change.", pros: ["Early warning of drift and reward hacking"], cons: ["Not comparable across prompts or models without care"] },
        { id: "entropy", name: "Entropy (diversity)", formula: "$H(\\pi) = -\\sum_y \\pi(y)\\log \\pi(y)$", what: "How spread out the replies are. Zero means the model always says the same thing.", pros: ["Detects mode collapse"], cons: ["Neither high nor low is correct on its own"] },
        { id: "win-rate", name: "Win rate vs the reference", formula: "$P\\big(r(y) > r(y')\\big),\; y\\sim\\pi,\; y'\\sim\\pi_{\\text{ref}}$", what: "How often a sample from the tuned model beats a sample from the reference. In practice judged by people or a strong model.", pros: ["Easy to interpret", "Matches how preference tuning is evaluated"], cons: ["Depends on the judge, and on length and style biases"] },
        { id: "bad-mass", name: "Harmful-reply rate", formula: "$P_{y\\sim\\pi}\\big(r(y)<0\\big)$", what: "Probability of a reply the reward model scores as bad. A safety metric tracked alongside helpfulness.", pros: ["Targets the failures that matter most"], cons: ["Only catches what the reward model knows about"] },
      ],
    },
  ],
});
