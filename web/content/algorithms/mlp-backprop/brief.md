# MLP & Backpropagation: design brief

Agreed with the user on 2026-11-17 (M0 pilot), before building visuals.

- **Playground**: two tabs.
  - **Train**: a network learns a shared 2-D dataset. You see the decision-boundary heatmap with data points, a network diagram (edge colour = weight sign, thickness = size) and the train/test loss curve.
  - **Inspect one step**: a 2-2-1 sigmoid network on the four XOR corners. It steps forward (hidden) → forward (output) → loss → backward (output) → backward (hidden) → update, showing every activation, δ and ∂L/∂w with the actual numbers.
- **Step granularity**: Train uses one mini-batch SGD update per step. Inspect uses one phase per step.
- **Controls (Train)**: dataset and noise; hidden layers (1–3) and neurons (1–8); activation (tanh / ReLU / sigmoid); learning rate and batch size; L2 penalty. Changing any of them restarts training. The default (Circles, 1×4 tanh, η = 1, batch 16) reaches 95% in about 200 steps.
- **Explainer video**: three short scenes. 1) ForwardPass: ManimML 2-4-4-1 forward pass. 2) ChainRule: one path w → z → a → L, local slopes multiplied. 3) BackwardPass: orange gradients flow right to left, then the weights update.
- **Math depth**: words first, minimal math in the intuition. Equations live in the cheat sheet's "Key equations" block and in the Inspect tab's worked numbers.
- **Interview focus**: why nonlinearity, why backprop is cheap, zero-init symmetry, vanishing gradients, the sigmoid + BCE gradient, LR/batch interplay, dead ReLUs, the 2-layer derivation, gradient checking.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: XorFromLayers (Solving XOR with a hidden layer) · MoreNeuronsMoreBends (How many hidden neurons does a circle need?) · BlameGame (Backpropagation: who is to blame, and by how much?).
- **Real-world examples**: It was invented more than once, Everywhere in modern AI, Tabular predictions and embeddings.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
