# Weight Initialization: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a 12-layer, 48-wide random network fed a batch of inputs. It shows activation spread per layer (exploding, collapsing or steady), gradient size per layer, and a histogram of one layer's activations (layer slider). A symmetry readout shows how many units are clones of each other, which happens with zero init.
- **No steps**: forward and backward only, recomputed instantly.
- **Controls**: initialisation (zeros, too small, too large, Xavier, He), activation (tanh, ReLU, linear), depth, layer to inspect.
- **Video**: one scene. Signal strength per layer shrinks, explodes, or stays level depending on the init scale.
- **Interview focus**: why not zeros, Xavier vs He derivation, fan-in/fan-out, init and activation pairing, initialising biases and residual branches.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: FiftyMultiplications (Fifty layers is fifty multiplications) · SignalThroughLayers (Twenty layers, four ways to start) · IdenticalTwins (Why not start every weight at zero?).
- **Real-world examples**: Why very deep networks used to fail, Training from scratch vs fine-tuning, Debugging a network that won’t learn.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
