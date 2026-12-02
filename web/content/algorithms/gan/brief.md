# Generative Adversarial Network: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a 1-D GAN. Real data comes from a chosen distribution (one bump, two bumps, three bumps). A small generator turns noise into samples and a small discriminator scores how real a value looks. Each step is one discriminator update and one generator update. You see the histograms of real (bars) vs generated (line), the discriminator's belief curve D(x), and both losses. Mode collapse on the multi-bump targets is visible.
- **Controls**: target, learning rate, discriminator steps per generator step, seed.
- **Video**: one scene. A forger and a detective improve against each other until the fakes match.
- **Interview focus**: the minimax game, non-saturating generator loss, mode collapse, training instability and fixes (WGAN, spectral norm, TTUR), evaluation (FID), GANs vs diffusion.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: BeTheForger (You are the forger) · WatchThemTrain (Watch a real GAN learn).
- **Real-world examples**: This person does not exist.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
