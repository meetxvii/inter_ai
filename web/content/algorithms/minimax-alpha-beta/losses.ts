import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Minimax optimises a **utility**: win/draw/loss at the end of the game, from the point of view of the player to move. Real games are too deep to search to the end, so the search stops at a horizon and an **evaluation function** stands in for the utility there. That function plays the role a loss plays in learning: it decides which positions look good. Learned evaluations (AlphaZero's value network) are literally trained with a regression loss on game outcomes.",
  tryThis:
    "At **depth 1**, the *two-in-a-row threats* evaluation picks an optimal move in about 92% of the test positions; *zero* and *random* manage about 60%. Raise the depth: every curve climbs, and all reach 100% by depth 6, where the search sees every game to its end and the evaluation no longer matters.",
  groups: [
    {
      title: "Utilities and evaluation functions",
      kind: "objective",
      blurb: "Negamax convention: values are from the perspective of the player to move, so a child's value is negated.",
      entries: [
        {
          id: "terminal-utility",
          name: "Terminal utility",
          formula: "$U(s) \\in \\{+1, 0, -1\\}$ (win / draw / loss)",
          what: "The true objective. Minimax backs it up exactly: $V(s) = \\max_a -V(\\text{result}(s, a))$.",
          pros: ["Exact: perfect play when the whole tree is searched"],
          cons: ["Needs search to the end of the game: infeasible for chess or Go"],
          standard: true,
        },
        {
          id: "handcrafted-eval",
          name: "Handcrafted evaluation (weighted features)",
          formula: "$\\text{eval}(s) = \\sum_i w_i f_i(s)$",
          what: "Features such as material, mobility, open lines or threats, combined linearly. Classical chess engines tuned thousands of them.",
          pros: ["Fast; encodes expert knowledge", "Weights can be tuned from data (Texel tuning)"],
          cons: ["Misses anything the features don't express", "Horizon effect: delays bad news past the cutoff"],
        },
        {
          id: "learned-value",
          name: "Learned value function",
          formula: "$\\min_\\theta\\ (z - v_\\theta(s))^2$ ,  $z$ = game outcome",
          what: "AlphaZero trains a value network on self-play outcomes with MSE (plus a cross-entropy policy loss). Modern chess engines use small NNUE networks trained the same way.",
          pros: ["Captures patterns no feature list contains", "Superhuman strength"],
          cons: ["Expensive to train and to evaluate", "Opaque"],
        },
        {
          id: "quiescence",
          name: "Quiescence / horizon handling",
          formula: "extend search at unstable positions before evaluating",
          what: "Only evaluate quiet positions: keep searching captures and checks past the depth limit so the evaluation isn't fooled mid-exchange.",
          pros: ["Fixes the worst horizon-effect blunders"],
          cons: ["Extra search; needs a notion of \"quiet\""],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "move-agreement",
          name: "Optimal-move rate / blunder rate",
          formula: "$\\frac1N\\#\\{s : V^*(\\text{chosen}(s)) = V^*(s)\\}$",
          what: "On positions with a known solution: how often the chosen move keeps the game-theoretic value. Blunders throw a win or draw away.",
          pros: ["Directly measures decision quality"],
          cons: ["Needs solved positions (endgame tablebases, small games)"],
          standard: true,
        },
        {
          id: "nodes-searched",
          name: "Nodes searched",
          formula: "$\\#$ positions visited (per move)",
          what: "The cost side. Alpha-beta with perfect move ordering visits about $b^{d/2}$ nodes instead of $b^d$, which lets the search go twice as deep.",
          pros: ["Hardware-independent effort measure"],
          cons: ["Ignores the evaluation function's own cost"],
        },
        {
          id: "elo",
          name: "Playing strength (Elo / win rate)",
          formula: "$P(\\text{A beats B}) = \\dfrac{1}{1 + 10^{(R_B - R_A)/400}}$",
          what: "Head-to-head match results converted to a rating. The final test of any evaluation or search change.",
          pros: ["Measures what matters: winning games"],
          cons: ["Needs many games for statistical significance"],
        },
        {
          id: "value-error-game",
          name: "Evaluation error vs ground truth",
          formula: "$\\mathbb E\\,|\\text{eval}(s) - V^*(s)|$ or outcome-prediction accuracy",
          what: "How well the evaluation alone predicts the true result; also the training loss for learned evaluations.",
          pros: ["Separates evaluation quality from search depth"],
          cons: ["A better-correlated evaluation isn't always the one that plays best"],
        },
      ],
    },
  ],
});
