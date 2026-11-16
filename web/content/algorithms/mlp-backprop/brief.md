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
