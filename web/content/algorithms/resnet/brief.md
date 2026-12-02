# Residual Networks: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground, two panels**:
  - **Gradient at initialisation**: the size of the gradient reaching each layer, for a plain deep stack vs a residual stack. The plain stack's gradient fades toward the input; the residual one's stays level.
  - **Training race**: a plain and a residual network of equal depth (width 8) fit the same 1-D curve with Adam, one step each per step. You see both loss curves and both fits.
- **Controls**: depth (4–40), activation of the plain stack (tanh/ReLU), learning rate.
- **Video**: one scene. A gradient fades through a plain stack but takes the shortcut through a residual one.
- **Interview focus**: the degradation problem, identity shortcuts and gradient flow, projection shortcuts, pre-activation blocks, residuals in Transformers, "ensembles of shallow paths".

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: EditNotRewrite (Rewrite the message, or edit it?) · ExpressLane (How much learning signal reaches each block?) · TrainingRace (Same depth, same data: plain vs residual).
- **Real-world examples**: ImageNet 2015, A useful way to think about Transformers.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
