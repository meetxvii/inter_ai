# Autoencoders & VAE: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: 2-D data on a curve (circle, spiral, moons) squeezed through a **1-number bottleneck** by a 2→16→1→16→2 network trained live with Adam. The plot shows each point's reconstruction (linked to the original) and the decoder's curve over the whole latent range, i.e. the learned 1-D manifold. **VAE mode** samples z = μ + σε with a KL penalty weighted by β, and shows new points generated from z ~ N(0, 1).
- **Step granularity**: one full-batch Adam update (up to 1500).
- **Controls**: dataset, autoencoder vs VAE, β, learning rate, seed.
- **Video**: one scene. Encode → bottleneck → decode; the VAE's latent space is smooth, so random z gives plausible samples.
- **Interview focus**: bottleneck and undercomplete AEs, AE vs PCA, denoising AEs, the VAE objective (ELBO), reparameterisation trick, β and posterior collapse, AE vs VAE vs GAN vs diffusion.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: OneNumberPerPoint (Describe each point with a single number) · CodeSpace (Autoencoder vs VAE: what does the code space look like?).
- **Real-world examples**: Spotting faulty machines, Walking through the space, Inside image generators, Science and drug discovery.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
