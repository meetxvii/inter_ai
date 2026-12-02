import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Attention weights are usually trained only **indirectly**, through the task loss (cross-entropy on the outputs) flowing back through the softmax. That makes two things matter: whether the softmax can pass gradient at all (the $1/\\sqrt{d}$ scale), and, when you do supervise attention directly (alignment, distillation), which loss you put on the weights.",
  tryThis:
    "With d = 256 and scaling **off**, the softmax puts all its weight on one key and its Jacobian norm is about $10^{-8}$. MSE on the weights then gets almost no gradient, while cross-entropy to the gold key still gets a large one. Turn scaling **on** and every loss gets a healthy gradient again.",
  groups: [
    {
      title: "Losses that shape attention",
      kind: "objective",
      blurb: "$a = \\operatorname{softmax}(QK^\\top / \\sqrt{d})$ for one query; $t$ = gold key, $q^\\ast$ = teacher distribution.",
      entries: [
        {
          id: "task-loss",
          name: "Task loss through attention (indirect)",
          formula: "$\\frac{\\partial L}{\\partial s_j} = a_j\\Big(\\frac{\\partial L}{\\partial a_j} - \\sum_k a_k \\frac{\\partial L}{\\partial a_k}\\Big)$",
          what: "The usual case: the downstream loss (e.g. next-token cross-entropy) trains the scores through the softmax Jacobian $\\operatorname{diag}(a) - aa^\\top$, which vanishes when $a$ is one-hot.",
          pros: ["No attention labels needed", "Attention learns whatever helps the task"],
          cons: ["Saturated softmax blocks the gradient, hence the $1/\\sqrt d$ scale", "Attention maps aren't guaranteed to be interpretable explanations"],
          standard: true,
        },
        {
          id: "alignment-ce",
          name: "Supervised alignment (cross-entropy)",
          formula: "$-\\log a_t$",
          what: "Push attention onto a known gold key (word alignments in translation, grounding boxes). The log cancels the softmax's exponent, so the gradient on the scores is $a - e_t$.",
          pros: ["Strong gradient even when attention is confidently wrong", "Interpretable, controllable attention"],
          cons: ["Needs alignment labels", "Over-constrains heads that could learn something better"],
        },
        {
          id: "attention-kl",
          name: "Attention distillation (KL)",
          formula: "$\\mathrm{KL}(q^\\ast \\,\\Vert\\, a) = \\sum_j q^\\ast_j \\log \\frac{q^\\ast_j}{a_j}$",
          what: "Match a teacher's soft attention maps (TinyBERT, MiniLM distil attention distributions or relations).",
          pros: ["Transfers how the teacher routes information, not just its outputs"],
          cons: ["Needs head-to-head correspondence between teacher and student"],
        },
        {
          id: "attention-mse",
          name: "MSE on attention weights",
          formula: "$\\sum_j (a_j - q^\\ast_j)^2$",
          what: "Bounded alternative to KL. Its gradient carries the softmax Jacobian factor, so it vanishes for saturated, wrong attention.",
          pros: ["Bounded and simple"],
          cons: ["Weak gradient exactly when attention is most wrong"],
        },
        {
          id: "entropy-reg",
          name: "Entropy regulariser",
          formula: "$\\pm\\lambda\\,H(a) = \\mp\\lambda\\sum_j a_j \\log a_j$",
          what: "Penalise entropy for sharper, sparser attention, or reward it to prevent collapse onto one key. Related: sparsemax and entmax replace softmax to get exact zeros.",
          pros: ["Controls how focused heads are"],
          cons: ["Another coefficient; sharp attention isn't always better"],
        },
      ],
    },
    {
      title: "Metrics on attention",
      kind: "metric",
      entries: [
        {
          id: "attention-entropy",
          name: "Attention entropy / effective span",
          formula: "$H(a)$ ,  $e^{H(a)}$",
          what: "How spread out a head is: $e^H$ is the effective number of keys attended to. Entropy collapse (near 0 early in training) is a known instability in large Transformers.",
          pros: ["Cheap per-head diagnostic", "Flags collapsed or uniform heads"],
          cons: ["Says nothing about whether the attended keys are the right ones"],
          standard: true,
        },
        {
          id: "softmax-jacobian",
          name: "Softmax Jacobian norm",
          formula: "$\\lVert \\operatorname{diag}(a) - aa^\\top \\rVert_F$",
          what: "Upper bound on how much gradient reaches the scores. It is zero for one-hot attention, which is why unscaled dot products train poorly at large $d$.",
          pros: ["Explains the $1/\\sqrt d$ scale numerically"],
          cons: ["A diagnostic, not a goal"],
        },
        {
          id: "alignment-error",
          name: "Alignment error rate",
          formula: "$1 - \\frac{|A \\cap S| + |A \\cap P|}{|A| + |S|}$",
          what: "For translation: how well argmax attention matches human word alignments (sure $S$ and possible $P$ links).",
          pros: ["Measures interpretability against ground truth"],
          cons: ["Needs gold alignments; attention ≠ explanation"],
        },
        {
          id: "head-importance",
          name: "Head importance (ablation)",
          formula: "$L(\\text{head masked}) - L(\\text{full})$",
          what: "How much the task loss rises when a head is masked. Many heads can be pruned with little loss (Michel et al., 2019).",
          pros: ["Finds redundant heads to prune"],
          cons: ["Heads interact, so one-at-a-time ablation misses redundancy"],
        },
      ],
    },
  ],
});
