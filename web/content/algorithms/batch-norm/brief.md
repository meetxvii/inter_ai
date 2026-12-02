# Batch Normalization: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: the same deep random network as the weight-init page, run with and without batch norm side by side. You see activation spread per layer for both, a histogram of the chosen layer (with BN), and how noisy a single unit's batch mean is for the chosen batch size (the "regularising noise" of BN).
- **No steps**: forward only, recomputed instantly.
- **Controls**: activation, init scale multiplier (deliberately mis-scale it, then let BN rescue it), batch size, depth, layer to inspect.
- **Video**: one scene. A drifting, widening activation histogram is re-centred and re-scaled to mean 0, std 1 at every layer.
- **Interview focus**: what BN computes, train vs inference (running statistics), why it speeds training, the batch-size dependence, LayerNorm vs BatchNorm, where to put it.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: NormaliseOneBatch (Normalising one neuron’s outputs for one batch) · Rescue (Batch norm rescuing a badly started network) · SmallBatchWobble (Small batches give wobbly statistics).
- **Real-world examples**: Why it works is still debated, Image models, Language models.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
