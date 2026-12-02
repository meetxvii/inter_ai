# Diffusion Models: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: 2-D data (shared datasets).
  - **Forward process**: a slider t from 0 to T shows the data blurred by the noising schedule into a Gaussian cloud.
  - **Reverse process**: each step is one denoising step for 300 samples starting from pure noise, using the exact optimal denoiser for the training points, E[x₀ | xₜ]. That is a softmax-weighted average of the data, so no training is needed. Sample trails show the paths; a "smoothing" control widens the denoiser so samples land between training points instead of exactly on them, the memorisation-vs-generalisation trade-off that real networks navigate.
- **Controls**: dataset, sampler (stochastic DDPM vs deterministic DDIM), smoothing, seed.
- **Video**: one scene. Noise is added step by step, then removed step by step.
- **Interview focus**: forward/reverse process, noise-prediction objective, schedules, DDPM vs DDIM, score matching, classifier-free guidance, latent diffusion, memorisation.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: DissolveIntoNoise (Adding noise, a little at a time) · OneDenoisingGuess (One denoising guess) · FromNoiseToData (Generating from pure noise).
- **Real-world examples**: Turning words into pictures, Image and video generators, Photo editing, Science.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
