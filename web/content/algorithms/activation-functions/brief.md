# Activation Functions: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: pick an activation. You see the function (blue) and its derivative (dashed) on [−4, 4]. Beside it is a live experiment: a random 32-wide network of chosen depth, with the activation's recommended initialisation (or plain Xavier). It measures the gradient size reaching each layer, for every activation at once, so vanishing gradients show up as lines dropping toward zero.
- **No steps**: everything recomputes instantly.
- **Controls**: activation, depth, initialisation (recommended vs Xavier for all).
- **Video**: one scene. Sigmoid's derivative is at most 0.25, so multiplying through ten layers leaves almost nothing.
- **Interview focus**: why non-linearity, vanishing gradients, dying ReLU, why ReLU/GELU are defaults, softmax for outputs, choosing an activation per output type.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: NoBendNoDepth (Fitting a wavy curve with a layer of neurons) · ShapeAndSlope (Each activation’s shape, and its slope) · FadingSignal (How much blame reaches the first layer?).
- **Real-world examples**: Like a game of telephone, Every deep network, Speed on phones and chips.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
