# Perceptron: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review.**

- **Playground**: the perceptron learning rule on a shared 2-D dataset, one sample per step. The visited sample is ringed; when it's misclassified the weights jump and the boundary (ink line) moves. The weight vector is drawn as an arrow, normal to the boundary.
- **Controls**: dataset and noise, learning rate, seed (visit order).
- **Side panel**: mistakes per epoch; the run stops after an epoch with no mistakes (converged) or 50 epochs (it never converges on XOR).
- **Video**: one scene. A misclassified point pulls the line toward itself until everything is on the right side.
- **Interview focus**: the update rule, the convergence theorem, XOR and linear separability, perceptron vs logistic regression, the link to the hinge loss and SVMs.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: BeachNeuron (Should I go to the beach?) · LearnFromMistakes (Learning by fixing one mistake at a time) · XorWall (The problem that stalled the field).
- **Real-world examples**: Every neural network, Fast linear classifiers, Online learning.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
