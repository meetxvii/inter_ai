# Recurrent Neural Network: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: an 8-unit tanh RNN whose recurrent matrix is a random orthogonal matrix scaled by ρ, so ρ alone sets how strongly the state is carried forward. An input pulse arrives at step 3.
  - Heatmap of the hidden state over 40 steps.
  - How much of the pulse is still detectable in the state at each step (memory).
  - The gradient flowing back through time from the last step (vanishing for ρ < 1, exploding for ρ > 1 in the linear case).
- **No steps**: instant.
- **Controls**: ρ, tanh vs linear, seed.
- **Video**: one scene. The same weights are applied at every time step (unrolling), and a gradient shrinks as it travels back.
- **Interview focus**: unrolling and weight sharing, BPTT, vanishing/exploding gradients, gradient clipping, truncated BPTT, why LSTMs and attention.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: ReadingOneWordAtATime (Reading a review one word at a time) · HowLongItRemembers (How long does an RNN remember?).
- **Real-world examples**: Phone keyboards, Speech and translation, 2014–2017, Time series.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
