# Support Vector Machine: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: a soft-margin SVM trained by simplified SMO on a shared 2-D dataset. The decision boundary (f = 0) is a solid ink line and the margins (f = ±1) are dashed. Support vectors (α > 0) are ringed. The shading is the decision value.
- **Step granularity**: one SMO pass over all the dual variables, until a few passes in a row change nothing.
- **Controls**: dataset and noise, kernel (linear or RBF), C, γ (RBF only).
- **Side panel**: support-vector count, margin width (linear), accuracy and passes; a short reading of what C and γ are doing.
- **Explainer video**: one ~25 s scene. Many lines separate the data; the SVM picks the widest street, and only the points on its kerbs matter.
- **Math depth**: words first; primal, dual and hinge loss in the cheat sheet.
- **Interview focus**: margin and support vectors, C as a trade-off, the kernel trick, γ, scaling, SVM vs logistic regression, the cost on large n, probability outputs.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: WidestRoad (Build the widest road between two villages) · OnlyTheEdges (Only the houses at the roadside matter) · StrictOrForgiving (Overlapping villages: how strict should we be?) · LiftToSeparate (The kernel trick in one picture) · BendyBoundary (Curved roads with the RBF kernel).
- **Real-world examples**: Handwritten digits in the 1990s, Text classification, Biology and medicine, Spotting the unusual.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
